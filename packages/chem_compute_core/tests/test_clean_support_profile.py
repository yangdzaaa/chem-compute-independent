"""A verified bare slab cancels against itself; it is not a third adsorbate receipt."""

from copy import deepcopy

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_free_energy_archive import FREE, example


def clean_path(root):
    request = example(root)
    profile = request["che_profile"]
    profile["support_zero"] = dict(state_id="*", from_state="H*", sites={"M": 1}, charge=0)
    profile["counts"]["*"] = dict(electrons=0, protons=0)
    profile["pathways"][0]["steps"].insert(0, dict(step_id="first", stoichiometry={"*": -1, "H*": 1}))
    profile["pathways"].append(dict(path_id="strip", steps=[
        dict(step_id="remove2", stoichiometry={"H2*": -1, "H*": 1}),
        dict(step_id="remove1", stoichiometry={"H*": -1, "*": 1}),
    ]))
    return request


def test_whole_support_cancellation_and_reverse_path(tmp_path):
    data = clean_path(tmp_path)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        result = call_mcp_tool(process, FREE, data, 2)
        assert result["status"] == "ok", result.get("blockers")
        assert len(result["rows"]) == 2
        profile = result["che_profile"]
        source = result["rows"][0]["static_sources"]["support"]
        zero = profile["support_zero"]
        assert zero["support"] == source and zero["support"]["formula"] == "Pt2"
        assert zero["basis"] == "identical_bare_support_cancellation"
        reference, reduced = profile["path_plot"]["series"]
        assert reference["energies_ev"] == pytest.approx([0, -0.09, -0.38])
        assert reduced["energies_ev"] == pytest.approx([0, 0.06, -0.08])
        add, strip = profile["series"][0]["pathways"]
        assert [step["delta_g_ev"] for step in add["steps"]] == pytest.approx([0.06, -0.14])
        assert strip["net_delta_g_ev"] == pytest.approx(-add["net_delta_g_ev"])
        assert add["net_electrons_consumed"] == 2 and strip["net_protons_consumed"] == -2
        assert add["limiting_potential_v"] == pytest.approx(0.09)
        plotted = profile["document"]["datasets"][1]["source"]["analysis_input_identity"]["*"]
        assert plotted["support_zero"] == zero and "delta_frequency_ev" not in plotted
        data["che_profile"]["plot_path_id"] = "strip"
        rev = call_mcp_tool(process, FREE, data, 3)["che_profile"]
        assert rev["path_plot"]["series"][1]["energies_ev"] == pytest.approx([0, 0.14, 0.08])

        for i, edit in enumerate([dict(charge=1), dict(sites={"M": 2}), dict(from_state="missing")], 4):
            altered = deepcopy(data)
            altered["che_profile"]["support_zero"].update(edit)
            invalid = call_mcp_tool(process, FREE, altered, i)
            assert "document" not in invalid.get("che_profile", {})
        changed = deepcopy(data)
        changed["che_profile"]["counts"]["*"]["electrons"] = 1
        assert call_mcp_tool(process, FREE, changed, 7)["status"] == "blocked"

        # A second path consumes a real gas molecule, not a second site or
        # another H+/e- pair. All counts below use the molecular reference.
        gas = deepcopy(data)
        adsorbate = gas["states"][1]
        gas["states"] = [adsorbate, dict(
            state_id="gas", net_formula="H2", sites={}, charge=0, converged=True, imaginary_modes=0,
            reference_state="CHE", temperature_k=300, method_profile="test", unit="eV",
            energy_reference="common", method_version="1",
            delta_static_ev=0.04, delta_frequency_ev=0.03, delta_reference_ev=-0.02,
            evidence=["synthetic independent gas state"],
        )]
        gas["reference_stoichiometry"] = {"H2*": {"H2": -1}, "gas": {"H2": -1}}
        gas["che_profile"]["support_zero"]["from_state"] = "H2*"
        gas["che_profile"].update(
            counts={n: dict(electrons=0, protons=0) for n in ("gas", "*", "H2*")},
            pathways=[dict(path_id="molecule", steps=[dict(
                step_id="adsorption", stoichiometry={"gas": -1, "*": -1, "H2*": 1},
            )])], plot_path_id="molecule",
        )
        molecular = call_mcp_tool(process, FREE, gas, 8)["che_profile"]
        assert molecular["path_plot"]["series"][1]["energies_ev"] == pytest.approx([0, -0.43])
        step = molecular["series"][0]["pathways"][0]["steps"][0]
        assert step["electrons_consumed"] == step["protons_consumed"] == 0
        assert step["site_residuals"] == {"M": 0}

    # Replay: a valid state on another cell cannot borrow the first clean surface.
    from chem_compute_campaign.free_energy_profile import che_profile

    for field, value in (("geometry_hash", "a"*64), ("artifact_sha256", "b"*64)):
        changed = deepcopy(result)
        row = changed["rows"][1]
        point = row["static_sources"]["support"]
        point[field] = value
        row["evidence"].append(value)
        reviewed = che_profile(changed, data["che_profile"])
        assert "document" not in reviewed
        assert reviewed["path_plot"]["status"] == "unresolved"
