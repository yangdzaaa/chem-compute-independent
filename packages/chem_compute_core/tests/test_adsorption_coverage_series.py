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
        profile["coverage_series"]["plot"] = "incremental_g_ev"
        missing = call_mcp_tool(process, FREE, only, 7)["che_profile"]["coverage_energy_table"]["plot"]
        assert missing["status"] == "unavailable" and "document" not in missing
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


def test_coverage_scatter_from_archive_and_reopen(tmp_path):
    import csv

    tmp_path = tmp_path / "project"
    tmp_path.mkdir()

    data = configurations(tmp_path)
    profile = data["che_profile"]
    cfg = profile["coverage_series"]
    # Free labels that spreadsheets might mistake for formulas are still valid
    # state IDs and site references; imported negative energies remain numeric.
    next(r for r in data["states"] if r["state_id"] == "H*")["state_id"] = "@H*"
    for mapping in (data["reference_stoichiometry"], profile["counts"], cfg["adsorbate_counts"]):
        mapping["@H*"] = mapping.pop("H*")
    cfg["site_basis_ref"] = "  =1+1"
    cfg["plot"] = "incremental_g_ev"
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path.parent / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        first = call_mcp_tool(process, FREE, data, 2)
        assert first["status"] == "ok", first.get("blockers")
        plot = first["che_profile"]["coverage_energy_table"]["plot"]
        document = plot["document"]
        assert document["kind"] == "scatter"
        assert "Incremental" in document["y_axis"]["label"]
        curve, = document["datasets"]  # no silent reference overlay
        assert curve["source"]["point_sources"]["H2*"]["increment_status"] == "choose_previous_configuration"
        assert [p["y"] for p in curve["points"]] == [pytest.approx(.06), pytest.approx(.11), None, None]

        cfg["predecessors"] = {"H2*": "alt"}
        profile["conditions"].append(profile["reference"])
        reply = call_mcp_tool(process, FREE, data, 3)
        plot = reply["che_profile"]["coverage_energy_table"]["plot"]
        document = plot["document"]
        biased, reference = document["datasets"]
        assert [p["x"] for p in biased["points"]] == [.25, .25, .5, 1.]
        assert biased["points"][2]["y"] == pytest.approx(-.19)
        assert reference["points"][2]["y"] == pytest.approx(-.34)
        inputs = biased["source"]["input_identity"]["coverage"]
        row = next(x for x in inputs["baseline"]["rows"] if x["state_id"] == "alt")
        origin = row["static_sources"]["adsorbed"]
        assert origin["source_dir"] == "alt"
        assert biased["source"]["point_sources"]["H2*"]["from_state"] == "alt"
        assert biased["points"][-1]["y"] is None
        cfg["plot"] = "average_g_ev"
        average = call_mcp_tool(process, FREE, data, 4)["che_profile"]["coverage_energy_table"]["plot"]
        assert average["figure_identity"] != plot["figure_identity"]
        assert average["document"]["datasets"][0]["points"][2]["y"] == pytest.approx(-.04)

        def invoke(i, operation, **kwargs):
            args = dict(operation=operation, path="coverage.plot.json", project_root=str(tmp_path), **kwargs)
            req = dict(server="visualization", tool="visualization_scientific_plot", arguments=args)
            return call_mcp_tool(process, "chem_compute_call_tool", req, i)["result"]

        saved = invoke(5, "save", document=document)
        assert saved.get("figure_identity") == plot["figure_identity"], saved
        (tmp_path / "alt" / "OUTCAR").unlink()
        reopened = invoke(6, "load")
        assert reopened["document"] == document
        rendered = invoke(7, "export", output_stem="coverage", formats=["svg"])
        assert rendered.get("status") == "exported", rendered
        assert (tmp_path / "coverage.svg").stat().st_size > 1000
        table = invoke(8, "export", output_stem="coverage", format="csv")
        assert table.get("figure_identity") == saved["figure_identity"], table
        with (tmp_path / "coverage.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 8
        assert rows[0]["point_id"] == '"@H*"'
        assert rows[0]["source.site_basis_ref"] == '"  =1+1"'
        assert rows[2]["point_id"] == "H2*" and float(rows[2]["y"]) == pytest.approx(-.19)
        assert rows[2]["source.from_state"] == "alt"
        assert rows[3]["y"] == "" and rows[3]["source.increment_status"] == "missing_previous_count"
        assert rows[2]["source.artifact_sha256"] == biased["source"]["point_sources"]["H2*"]["artifact_sha256"]
        assert rows[2]["source.potential_v"] == "0.15" and rows[6]["source.potential_v"] == "0.0"
        assert rows[2]["source.scale"] == "RHE" and rows[2]["source.metric"] == "incremental_g_ev"
        assert rows[2]["figure_identity"] == plot["figure_identity"]

        edited = reopened["document"]
        edited["title"] = "Revised title"
        saved_edit = invoke(9, "save", document=edited, base_sha256=reopened["sha256"])
        revised = invoke(10, "export", output_stem="revised", format="csv")
        assert revised["figure_identity"] == saved_edit["figure_identity"] != saved["figure_identity"]
        edited["datasets"][0]["points"][2]["y"] = -1
        invoke(11, "save", document=edited, base_sha256=saved_edit["sha256"])
        blocked = invoke(12, "export", output_stem="changed", format="csv")
        assert "coverage_plot_source_mismatch" in str(blocked)
        assert not (tmp_path / "changed.csv").exists()
