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


@pytest.mark.parametrize("gas", [False, True])
def test_recondition_archived_coverage_without_reopening_static_outputs(tmp_path, monkeypatch, gas):
    import csv
    import math

    from _mcp_router_helpers import load_mcp_module
    from scipy.constants import Boltzmann, elementary_charge

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "data"))
    compute = load_mcp_module("project_vasp")._ProjectVaspActions(None).free_energy
    plot = load_mcp_module("servers.visualization").visualization_scientific_plot
    data = configurations(root)
    profile = data["che_profile"]
    config = profile["coverage_series"]
    config.update(plot="average_g_ev", predecessors={"H2*": "alt"})
    if gas:
        for state in data["states"]:
            profile["counts"][state["state_id"]] = dict(electrons=0, protons=0)
            del state["delta_reference_ev"]
        data["vasp_sources"]["references"]["H2"]["thermal_correction"] = dict(
            kind="standard_gibbs_minus_electronic", unit="eV", value=-.02, reference_state="CHE",
            temperature_k=300, standard_state="gas", formula="H2", evidence_ref="fixture", standard_pressure_bar=2.,
        )
        config["ideal_gas_sweep"] = dict(reference_id="H2", partial_pressures_bar=[2.])
    document = compute(data)["che_profile"]["coverage_energy_table"]["plot"]["document"]

    def call(path, operation="save", **args):
        return plot(dict(operation=operation, path=path, project_root=str(root), **args))

    old = "coverage.plot.json"
    original = call(old, document=document)
    assert original["status"] == "saved"
    for archive in root.glob("*/OUTCAR"):
        archive.unlink()
    if gas:
        controls = dict(partial_pressures_bar=[.2, 2., 20.])
        expected = -.34 - .5 * Boltzmann * 300 / elementary_charge * math.log(10)
    else:
        controls = dict(conditions=[dict(potential_v=v, ph=0, scale="RHE") for v in (-.2, 0., .1)])
        expected = -.34 + .1
    task = dict(source_plot=old, plot="incremental_g_ev", **controls)
    changed = call("new.plot.json", task=task)
    assert changed["status"] == "saved", changed
    assert changed["source_revision"] == original["sha256"]
    assert call(old, "load")["sha256"] == original["sha256"]
    curves = call("new.plot.json", "load")["document"]["datasets"]
    assert len(curves) == 3
    assert curves[-1]["points"][2]["y"] == pytest.approx(expected)
    assert curves[-1]["points"][3]["y"] is None
    exported = call("new.csv", task=task, format="csv")
    assert exported["figure_identity"] == changed["figure_identity"]
    with (root / "new.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert rows[0]["source_revision"] == original["sha256"]
    assert rows[0]["derived_from"] == "stored_coverage_ledger"
    assert rows[-2]["source.from_state"] == "alt" and float(rows[-2]["y"]) == pytest.approx(expected)
    reopened = call("new.plot.json", "export", output_stem="replay", format="csv")
    assert reopened["sha256"] == exported["sha256"]
    assert call(old, task=task, base_sha256=original["sha256"])["status"] == "blocked"
    assert call("bad.json", task=dict(task, temperature_k=600))["status"] == "blocked"
    document["datasets"][0]["points"][0]["y"] += 1
    call(old, document=document, base_sha256=original["sha256"])
    assert call("bad.json", task=task)["status"] == "blocked"
    assert not (root / "bad.json").exists()


def test_archived_coverage_and_che_step_share_surface_checks(tmp_path):
    data = example(tmp_path)
    cfg = data["che_profile"]["coverage_series"] = dict(
        unit_formula="H", sites_per_cell=4, sites_per_adsorbate=1, site_basis_ref="synthetic four sites",
        adsorbate_counts={"H*": 1, "H2*": 2}, plot="incremental_g_ev",
    )
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))

    def cell(label, vector):
        # Keep fractional and Cartesian positions unchanged (all lie along a).
        for filename in ("POSCAR", "OUTCAR"):
            path = tmp_path / label / filename
            lines = path.read_text().splitlines()
            lines[3 if filename == "POSCAR" else 2] = vector
            path.write_text("\n".join(lines) + "\n")

    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        for seq, vector in enumerate(("0 10 0", "0 10.000001 0"), 2):
            cell("two", vector)
            profile = call_mcp_tool(process, FREE, data, seq)["che_profile"]
            two = profile["coverage_energy_table"]["rows"][1]
            assert two["conditions"][0]["average_g_ev"] == pytest.approx(-.19)
            assert two["conditions"][0]["incremental_g_ev"] == pytest.approx(-.29)
            assert two["conditions"][1]["incremental_g_ev"] == pytest.approx(-.14)
        for seq, vector in enumerate(("1 10 0", "0 20 0"), 4):
            cell("two", vector)
            result = call_mcp_tool(process, FREE, data, seq)
            assert result["unavailable_states"] == {"H2*": "che_surface_cell_mismatch"}
            table = result["che_profile"]["coverage_energy_table"]
            assert table["missing_states"] == ["H2*"]
            assert [r["state_id"] for r in table["rows"]] == ["H*"]
        path = deepcopy(data)
        del path["che_profile"]["coverage_series"]
        response = call_mcp_tool(process, FREE, path, 6)
        step = response["che_profile"]["series"][0]["pathways"][0]["steps"][0]
        assert step["status"] == "unresolved" and "delta_g_ev" not in step

        # A separate, correctly matched cell has its own mean, not this increment.
        cell("clean", "0 20 0")
        single = deepcopy(data)
        single["states"] = single["states"][1:]
        single["che_profile"] = dict(
            coverage_series=dict(cfg, adsorbate_counts={"H2*": 2}),
            counts={"H2*": data["che_profile"]["counts"]["H2*"]},
            **{k: data["che_profile"][k] for k in ("basis", "reference", "reference_ref", "conditions")},
        )
        alone = call_mcp_tool(process, FREE, single, 7)
        point = alone["che_profile"]["coverage_energy_table"]["rows"][0]["conditions"][0]
        assert point["average_g_ev"] == pytest.approx(-.19) and point["incremental_g_ev"] is None

        for label in ("clean", "two"):
            cell(label, "0 10 0")
        for label, flag in (("one", "T"), ("two", "F")):
            for filename in ("INCAR", "OUTCAR"):
                p = tmp_path / label / filename
                p.write_text(f"LSOL={flag}\n" + p.read_text())
        profile = call_mcp_tool(process, FREE, data, 8)["che_profile"]
        table = profile["coverage_energy_table"]
        two = table["rows"][1]
        assert table["status"] == "partial"
        assert two["increment_blockers"] == ["che_surface_solvent_mismatch:LSOL"]
        assert two["incremental_static_ev"] is None
        assert two["conditions"][1]["average_g_ev"] == pytest.approx(-.04)
        assert all(r["incremental_g_ev"] is None for r in two["conditions"])
        assert table["plot"]["document"]["datasets"][0]["points"][1]["y"] is None

    from chem_compute_campaign.free_energy_profile import che_profile

    missing = deepcopy(result)
    del missing["rows"][0]["static_sources"]["adsorbed"]["cell_ang"]
    with pytest.raises(ValueError, match="coverage_requires_bound_adsorbed_cell:H"):
        che_profile(missing, data["che_profile"])


def test_che_archive_checks_slab_smearing_before_e0_differences(tmp_path):
    data = example(tmp_path)
    data["che_profile"]["coverage_series"] = dict(
        unit_formula="H", sites_per_cell=4, sites_per_adsorbate=1, site_basis_ref="synthetic four sites",
        adsorbate_counts={"H*": 1, "H2*": 2}, plot="incremental_g_ev",
    )
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    original = {name: (tmp_path / name / "OUTCAR").read_text() for name in ("clean", "one", "two", "H2")}

    def output(name, mode=0, sigma=.05):
        header = "" if mode is None else f" ISMEAR = {mode}; SIGMA = {sigma}\n"
        (tmp_path / name / "OUTCAR").write_text(header + original[name])

    output("H2", -1, .35)  # Independent gas reference, not another slab.
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        for name in ("clean", "one", "two"):
            output(name)
        ok = call_mcp_tool(process, FREE, data, 2)
        point = ok["rows"][0]["static_sources"]["adsorbed"]
        assert point["energy_kind"] == "e_0_energy" and point["energy_ev"] == -105.2
        assert point["surface_settings"]["OUTCAR"] == {"ISMEAR": "0", "SIGMA": "0.05"}
        last = ok["che_profile"]["coverage_energy_table"]["rows"][1]
        assert last["conditions"][0]["incremental_g_ev"] == pytest.approx(-.29)

        for seq, (mode, tag) in enumerate(((-1, "ISMEAR"), (0, "SIGMA")), 3):
            output("two", mode, .20)
            result = call_mcp_tool(process, FREE, data, seq)
            assert result["unavailable_states"] == {"H2*": "che_surface_settings_review_required:" + tag}
            assert result["rows"][0]["static_sources"]["adsorbed"] == point
            assert result["che_profile"]["coverage_energy_table"]["missing_states"] == ["H2*"]

        output("clean", None)
        split = call_mcp_tool(process, FREE, data, 5)["che_profile"]
        last = split["coverage_energy_table"]["rows"][1]
        assert last["increment_blockers"] == ["che_surface_settings_review_required:SIGMA"]
        assert last["incremental_static_ev"] is None
        assert last["conditions"][0]["average_g_ev"] == pytest.approx(-.19)
        assert all(c["incremental_g_ev"] is None for c in last["conditions"])
        assert split["coverage_energy_table"]["plot"]["document"]["datasets"][0]["points"][1]["y"] is None
        for series in split["series"]:
            step = series["pathways"][0]["steps"][0]
            assert step["blockers"] == last["increment_blockers"] and "delta_g_ev" not in step

        output("two", None)
        unknown = call_mcp_tool(process, FREE, data, 6)
        assert unknown["status"] == "ok"
        assert not unknown["rows"][1]["static_sources"]["adsorbed"]["surface_settings"]["OUTCAR"]
        for name, width in (("one", .05), ("two", .20)):
            output(name, -5, width)
        assert call_mcp_tool(process, FREE, data, 7)["status"] == "ok"
