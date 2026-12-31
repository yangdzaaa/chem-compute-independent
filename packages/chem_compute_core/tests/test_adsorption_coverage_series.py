"""Whole-cell adsorption, per-molecule averages and named adjacent increments."""

from copy import deepcopy

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_free_energy_archive import FREE, create, example


def configurations(root):
    data = example(root)
    profile = data["che_profile"]
    profile.pop("pathways")
    profile.pop("plot_path_id")
    create(root, "four", {"Pt": 2, "H": 4}, -120.8)
    four = deepcopy(data["states"][1])
    four.update(state_id="four", net_formula="H4", delta_frequency_ev=0.4, delta_reference_ev=0.04,
                vasp_static=dict(source_dir="four", scientific_spec=dict(bonds=[
                    dict(i_1based=i, j_1based=i+1, min_ang=0.6, max_ang=1.1) for i in range(1, 6)
                ])))
    create(root, "alt", {"Pt": 2, "H": 1}, -105.15)
    for file in ("POSCAR", "OUTCAR"):
        path = root / "alt" / file
        path.write_text(path.read_text().replace("\n2 0 0", "\n1.9 0 0").replace("\n0.2 0 0", "\n0.19 0 0"))
    alt = deepcopy(data["states"][0])
    alt.update(state_id="alt")
    alt["vasp_static"]["source_dir"] = "alt"
    data["states"] = [four, alt, *reversed(data["states"])]
    data["reference_stoichiometry"].update(alt={"H2": "-1/2"}, four={"H2": -2})
    profile["counts"].update(alt=dict(electrons=1, protons=1), four=dict(electrons=4, protons=4))
    profile["coverage_series"] = dict(
        unit_formula="H", sites_per_cell=4, sites_per_adsorbate=1, site_basis_ref="synthetic four sites",
        adsorbate_counts={"four": 4, "H2*": 2, "alt": 1, "H*": 1},
    )
    return data


def test_coverage_mcp_chooses_no_unrequested_isomer_or_missing_count(tmp_path):
    data = configurations(tmp_path)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        first = call_mcp_tool(process, FREE, data, 2)
        assert first["status"] == "ok", first.get("blockers")
        table = first["che_profile"]["coverage_energy_table"]
        assert table["status"] == "partial"
        a, b, two, four = table["rows"]
        assert {a["state_id"], b["state_id"]} == {"H*", "alt"}
        assert two["increment_status"] == "choose_previous_configuration"
        assert two["incremental_static_ev"] is None and four["incremental_static_ev"] is None
        assert four["increment_status"] == "missing_previous_count"
        assert four["cell_static_ev"] == pytest.approx(-0.8)
        assert four["average_static_ev"] == pytest.approx(-0.2)
        assert four["occupied_fraction"] == 1

        options = data["che_profile"]["coverage_series"]
        options["predecessors"] = {"H2*": "alt"}
        chosen = call_mcp_tool(process, FREE, data, 3)
        table = chosen["che_profile"]["coverage_energy_table"]
        two = table["rows"][2]
        assert two["from_state"] == "alt" and two["occupied_fraction"] == 0.5
        assert two["incremental_static_ev"] == pytest.approx(-0.45)
        assert two["average_static_ev"] == pytest.approx(-0.3)
        ref, biased = two["conditions"]
        assert ref["incremental_g_ev"] == pytest.approx(-0.34)
        assert biased["incremental_g_ev"] == pytest.approx(-0.19)
        assert biased["average_g_ev"] == pytest.approx(-0.04)
        assert biased["cell_g_ev"] == pytest.approx(-0.08)
        assert table["rows"][-1]["conditions"][1]["incremental_g_ev"] is None
        options["predecessors"] = {"H2*": "H*"}
        data["states"].reverse()
        next_table = call_mcp_tool(process, FREE, data, 4)["che_profile"]["coverage_energy_table"]
        assert next_table["rows"][2]["conditions"][1]["incremental_g_ev"] == pytest.approx(-0.14)

        only = deepcopy(data)
        only["states"] = [r for r in only["states"] if r["state_id"] == "four"]
        profile = only["che_profile"]
        profile["counts"] = {"four": profile["counts"]["four"]}
        profile["coverage_series"].update(adsorbate_counts={"four": 4}, predecessors={})
        isolated = call_mcp_tool(process, FREE, only, 5)["che_profile"]["coverage_energy_table"]
        row, = isolated["rows"]
        assert row["average_static_ev"] == pytest.approx(-0.2) and row["incremental_static_ev"] is None
        profile["coverage_series"]["sites_per_adsorbate"] = 2
        rejected = call_mcp_tool(process, FREE, only, 6)
        assert "coverage_exceeds_declared_site_capacity" in str(rejected.get("blockers"))

    from chem_compute_campaign.free_energy_profile import che_profile
    for mutation in ("reference", "temperature", "support", "site", "cell"):
        case = deepcopy(chosen)
        row = case["rows"][1]
        if mutation == "reference":
            row["delta_reference_ev"] += 0.1
            row["delta_g_ev"] += 0.1
        if mutation == "temperature":
            row["temperature_k"] += 1
        if mutation == "support":
            row["static_sources"]["support"]["geometry_hash"] = "a"*64
        if mutation == "cell":
            row["static_sources"]["adsorbed"]["cell_ang"][0][0] *= 2
        if mutation == "site":
            row["sites"] = {"another": 1}
        with pytest.raises(ValueError):
            che_profile(case, data["che_profile"])
