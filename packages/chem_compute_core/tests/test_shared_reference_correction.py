"""One signed reference correction across multiple synthetic coverages."""

import math
from copy import deepcopy
from pathlib import Path

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from scipy.constants import Avogadro, elementary_charge
from test_free_energy_archive import FREE, create, example, frequency, retain
from test_project_execution_flow import project as project


def test_shared_reference_on_retained_static_to_che_path(project, monkeypatch):
    from chem_compute_campaign.periodic_handoff import check_static_sources

    _, args, evidence = project
    root = Path(args["project_root"])
    data = example(root)
    frequency(root, "one", 1)
    retain(project, monkeypatch, "one", data["states"][0]["vasp_static"]["scientific_spec"])
    data["states"][0]["vasp_static"] = dict(task_id=args["task_id"])
    manual = deepcopy(data)
    refs = data["vasp_sources"]["references"]
    ref = refs["gas"] = refs.pop("H2")
    ref["thermal_correction"] = dict(
        kind="standard_gibbs_minus_electronic", formula="H2", temperature_k=300,
        reference_state="CHE", standard_state="gas 1 bar", evidence_ref="synthetic gas table",
        unit="kJ/mol", value=-0.02 * Avogadro * elementary_charge / 1000,
    )
    for row in data["states"]:
        del row["delta_reference_ev"]
        terms = data["reference_stoichiometry"][row["state_id"]]
        terms["gas"] = terms.pop("H2")
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(root), CHEM_COMPUTE_EVIDENCE_ROOT=str(evidence))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        listing = call_mcp_tool(process, "chem_compute_list_tools",
                                dict(server="compute", tool=FREE, detail="full"), 2)
        schema = listing["tools"][0]["inputSchema"]["properties"]
        assert "delta_reference_ev" in schema["states"]["description"]
        assert "thermal_correction" in schema["states"]["description"]
        assert "standard_gibbs_minus_electronic" in schema["vasp_sources"]["properties"]["references"]["description"]
        old = call_mcp_tool(process, FREE, manual, 3)
        result = call_mcp_tool(process, FREE, data, 4)
        assert result["status"] == "ok", result.get("unavailable_states")
        first, second = result["rows"]
        assert [r["delta_g_ev"] for r in result["rows"]] == pytest.approx([r["delta_g_ev"] for r in old["rows"]])
        assert first["static_sources"]["adsorbed"]["origin"]["task_id"] == args["task_id"]
        assert [r["delta_reference_ev"] for r in (first, second)] == pytest.approx([0.01, 0.02])
        assert [r["delta_g_ev"] for r in (first, second)] == pytest.approx([-0.09, -0.38])
        assert "synthetic gas table" in first["evidence"]
        assert first["reference_formulas"]["gas"] == "H2"
        term = first["reference_corrections"]["gas"]
        assert term["coefficient"] == -0.5
        assert term["artifact_sha256"] == first["static_sources"]["references"]["gas"]["artifact_sha256"]
        profile = result["che_profile"]
        assert profile["path_plot"]["series"][1]["energies_ev"] == pytest.approx([0, -0.14])
        identity = profile["document"]["datasets"][1]["source"]["analysis_input_identity"]["H*"]
        assert identity["reference_corrections"]["gas"] == term
        for patch in (dict(delta_reference_ev=1), dict(reference_corrections={})):
            with pytest.raises(ValueError, match="reference_correction"):
                check_static_sources(first | patch)

        for i, bad in enumerate([
            dict(temperature_k=350), dict(formula="H"), dict(reference_state="other"),
            dict(kind="standard_gibbs"), dict(unit="kcal"), dict(evidence_ref=""),
        ], 5):
            invalid = deepcopy(data)
            invalid["vasp_sources"]["references"]["gas"]["thermal_correction"].update(bad)
            blocked = call_mcp_tool(process, FREE, invalid, i)
            assert blocked["status"] == "blocked", bad
        invalid = deepcopy(data)
        invalid["states"][0]["delta_reference_ev"] = 0.01
        blocked = call_mcp_tool(process, FREE, invalid, 12)
        assert blocked["status"] == "partial" and set(blocked["unavailable_states"]) == {"H*"}

        from ase.units import kB

        ref["thermal_correction"].update(value=-0.02, unit="eV")
        first = data["states"][0]
        del first["evidence"], first["delta_frequency_ev"], first["imaginary_modes"]
        first.update(vasp_adsorbate_harmonics=dict(source_dir="one-freq"), adsorbate_indices_1based=[3])
        result = call_mcp_tool(process, FREE, data, 13)
        assert result["status"] == "ok", result.get("unavailable_states")
        kt = kB * 300
        fvib = 3 * (0.025 + kt*math.log1p(-math.exp(-0.05/kt)))
        assert result["rows"][0]["delta_g_ev"] == pytest.approx(-0.2 + fvib + 0.01)


        oxygen_model(root, data, "gas")
        data.pop("che_profile")
        response = call_mcp_tool(process, FREE, data, 14)
        assert response["status"] == "ok", response
        row, = response["rows"]
        assert row["delta_reference_ev"] == pytest.approx(0.08)
        assert row["delta_static_ev"] == pytest.approx(-0.2)
        assert row["delta_g_ev"] == pytest.approx(-0.02)
        with pytest.raises(ValueError, match="requires_gibbs_basis"):
            check_static_sources(row | dict(energy_kind="electronic"))
        del refs["water"]["thermal_correction"]
        blocked = call_mcp_tool(process, FREE, data, 15)
        assert "reference_correction_missing_or_incompatible:water" in str(blocked)
        assert "rows" not in blocked


def oxygen_model(root, data, name):
    refs = data["vasp_sources"]["references"]
    ref = refs[name]
    # O* = slab+O - slab - H2O + H2: a produced reference has the opposite sign.
    create(root, "water", {"O": 1, "H": 2}, -14)
    # Synthetic H-O-H line with O at the centre. Keep POSCAR, fractional
    # coordinates and the sampled output frame in the same order.
    for file in ("POSCAR", "OUTCAR"):
        path = root / "water" / file
        text = path.read_text().replace("\n0 0 0\n1 0 0\n", "\n1 0 0\n0 0 0\n")
        text = text.replace("0.0 0 0\n0.1 0 0\n", "0.1 0 0\n0.0 0 0\n")
        text = text.replace("0 0 0 0 0 0\n1 0 0 0 0 0\n", "1 0 0 0 0 0\n0 0 0 0 0 0\n")
        path.write_text(text)
    create(root, "oxygen", {"Pt": 2, "O": 1}, -104.2)
    spec = data["states"][1]["vasp_static"]["scientific_spec"]
    bonds = dict(bonds=spec["bonds"][:2])
    oh = dict(bonds=[dict(bonds["bonds"][0], j_1based=j) for j in (2, 3)])
    refs["water"] = dict(source_dir="water", scientific_spec=oh, thermal_correction=dict(
        ref["thermal_correction"], formula="H2O", evidence_ref="synthetic steam", value=-0.1))
    oxygen = dict(data["states"][1], state_id="O*", net_formula="O", delta_frequency_ev=0.1,
                  vasp_static=dict(source_dir="oxygen", scientific_spec=bonds))
    data["states"] = [oxygen]
    data["reference_stoichiometry"] = {"O*": {"water": -1, name: 1}}


def test_ideal_gas_pressure_scan_from_standard_reference_and_archived_cells(tmp_path, monkeypatch):
    import csv
    import io

    from _mcp_router_helpers import load_mcp_module
    from chem_compute_campaign.free_energy_coverage_plot import coverage_csv
    from chem_compute_core.scientific_plot import ScientificPlot
    from scipy.constants import Boltzmann

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "data"))
    run = load_mcp_module("project_vasp")._ProjectVaspActions(None).free_energy
    data = example(root)
    ref = data["vasp_sources"]["references"]["H2"]
    correction = ref["thermal_correction"] = dict(
        kind="standard_gibbs_minus_electronic", formula="H2", temperature_k=300, unit="eV", value=-.02,
        reference_state="CHE", standard_state="synthetic gas", evidence_ref="fixture",
    )
    profile = data["che_profile"]
    profile.pop("pathways")
    profile.pop("plot_path_id")
    profile["conditions"] = [profile["reference"]]
    for row in data["states"]:
        del row["delta_reference_ev"]
        profile["counts"][row["state_id"]] = dict(electrons=0, protons=0)
    options = profile["coverage_series"] = dict(
        unit_formula="H", sites_per_cell=4, sites_per_adsorbate=1, site_basis_ref="fixture",
        adsorbate_counts={"H*": 1, "H2*": 2}, plot="incremental_g_ev",
    )

    def table():
        return run(deepcopy(data))["che_profile"]["coverage_energy_table"]

    baseline = table()
    assert "gas_conditions" not in baseline["rows"][0]
    original = ScientificPlot.model_validate(baseline["plot"]["document"])
    assert "partial_pressure_bar" not in coverage_csv(original)
    options["ideal_gas_sweep"] = dict(reference_id="H2", partial_pressures_bar=[.2, 2., 20.])
    with pytest.raises(ValueError, match="requires_standard_pressure"):
        table()
    correction["standard_pressure_bar"] = 2.
    output = table()
    kt = Boltzmann * 300 / elementary_charge
    shifts = [-kt*math.log(10), 0., kt*math.log(10)]
    one, two = output["rows"]
    assert one["conditions"] == baseline["rows"][0]["conditions"]
    for delta, first, second in zip(shifts, one["gas_conditions"], two["gas_conditions"], strict=True):
        assert first["cell_g_ev"] == pytest.approx(-.09 - .5*delta)
        assert second["cell_g_ev"] == pytest.approx(-.38 - delta)
        assert second["average_g_ev"] == pytest.approx(-.19 - .5*delta)
        assert second["incremental_g_ev"] == pytest.approx(-.29 - .5*delta)
    doc = ScientificPlot.model_validate(output["plot"]["document"])
    rows = list(csv.DictReader(io.StringIO(coverage_csv(doc))))
    assert [float(r["source.partial_pressure_bar"]) for r in rows] == [.2, .2, 2., 2., 20., 20.]
    assert float(rows[-1]["source.standard_pressure_bar"]) == 2.
    assert float(rows[-1]["source.cell_shift_ev"]) == pytest.approx(-shifts[-1])
    assert float(rows[-1]["source.metric_shift_ev"]) == pytest.approx(-.5*shifts[-1])
    assert float(rows[-1]["y"]) == pytest.approx(-.29 - .5*shifts[-1])
    options["ideal_gas_sweep"]["partial_pressures_bar"].append(0.)
    with pytest.raises(ValueError, match="partial_pressures_bar"):
        table()
    options["ideal_gas_sweep"]["partial_pressures_bar"].pop()
    profile["counts"]["H*"] = dict(electrons=1, protons=1)
    profile["counts"]["H2*"] = dict(electrons=2, protons=2)
    with pytest.raises(ValueError, match="neutral"):
        table()

    oxygen_model(root, data, "H2")
    profile["counts"] = {"O*": dict(electrons=0, protons=0)}
    options.update(unit_formula="O", adsorbate_counts={"O*": 1})
    produced, = table()["rows"]
    assert [r["cell_g_ev"] for r in produced["gas_conditions"]] == pytest.approx([-.02+d for d in shifts])
