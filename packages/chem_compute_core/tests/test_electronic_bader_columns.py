import pytest
from _mcp_router_helpers import load_mcp_module
from test_electronic_paired import paired_inputs


@pytest.mark.parametrize("bad", ["NaN", "*****", "7.5x", "Inf", "1E9999", "1_2"])
def test_unusable_basin_population_does_not_shift_distance_into_charge(tmp_path, bad):
    post = load_mcp_module("servers.electronic_post")
    (tmp_path / "ACF.dat").write_text(f"1 0 0 0 {bad} 7.5 8\nVACUUM CHARGE: 0\n")
    result = post.bader_run_and_parse({"workdir": str(tmp_path), "parse_only": True})
    assert result["status"] == "partial"
    assert result["summary"]["reason"] == "invalid_acf_row"
    assert "basin_electrons" not in result["summary"]


def test_element_column_and_exponents_and_conflicting_totals(tmp_path):
    post = load_mcp_module("servers.electronic_post")
    path = tmp_path / "ACF.dat"
    original = "1 Fe -1.5D-01 .2 0 7.5D+00 0 10\nVACUUM CHARGE: .5\nNUMBER OF ELECTRONS: 8\n"
    path.write_text(original)
    result = post.parse_bader_acf(path)
    assert result["xyz_angstrom"] == [[-0.15, 0.2, 0]]
    assert result["basin_electrons"] == [7.5]
    assert result["electron_balance_status"] == "consistent"
    for extra in ("NUMBER OF ELECTRONS: 9", "VACUUM CHARGE: .5 e-not-a-number"):
        path.write_text(original + extra + "\n")
        assert post.parse_bader_acf(path)["reason"] == "invalid_acf_summary"


def test_paired_cache_drops_only_damaged_charge_and_recovers(tmp_path):
    args = paired_inputs(tmp_path)
    args["dataset"]["workers"] = 1
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    first = render(args)["paired_changes"]["records"]
    path = tmp_path / "1" / "ACF.dat"
    original = path.read_text()
    path.write_text(original.replace("7.5 0 0", "NaN 7.5 0"))
    damaged = render(args)
    assert damaged["dataset"]["sources"]["1"]["issues"]["bader"] == "invalid_acf_row"
    records = damaged["paired_changes"]["records"]
    assert records["1"]["changes"]["metal.bader_net"]["delta"] is None
    assert records["1"]["changes"]["metal.ddec_net"]["delta"] == pytest.approx(0.4)
    assert records["2"]["changes"] == first["2"]["changes"]
    path.write_text(original)
    assert render(args)["paired_changes"]["records"]["1"]["changes"] == first["1"]["changes"]
