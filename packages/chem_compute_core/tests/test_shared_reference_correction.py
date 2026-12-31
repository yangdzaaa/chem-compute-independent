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
        data["reference_stoichiometry"] = {"O*": {"water": -1, "gas": 1}}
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
