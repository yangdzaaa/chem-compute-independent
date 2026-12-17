import pytest
from _mcp_router_helpers import load_mcp_module


def test_layer_selection_and_incomparable_references():
    reaction_profile = load_mcp_module("servers.reaction_profile")

    def table(*nodes):
        return reaction_profile.reaction_profile_energy_table({"nodes": list(nodes)})

    ordinary = {"last_scf_energy_hartree": -2}
    oniom = {
        **ordinary,
        "family_evidence": {"oniom_extrapolated_energy_hartree": -6, "oniom_layers_complete": True},
    }
    cp = {
        **ordinary,
        "family_evidence": {
            "counterpoise_corrected_energy_hartree": -4,
            "bsse_energy_hartree": 0.1,
        },
    }
    assert table(oniom)["table"][0]["energy_hartree"] == -6
    assert table(cp)["table"][0]["energy_hartree"] == -4
    assert table(cp, ordinary)["status"] == "BLOCK"
    correlated = dict(ordinary, printed_electronic={"correlated_total_hartree": {"MP2": -3}})
    assert table(correlated)["status"] == "BLOCK"
    assert table(dict(correlated, level="MP2"))["table"][0]["energy_hartree"] == -3
    assert table(dict(correlated, level="MP2"), ordinary)["status"] == "BLOCK"
    assert table(cp, oniom)["status"] == "BLOCK"
    assert table({**ordinary, "energy_scope": "qmmm"})["status"] == "BLOCK"
    assert table({**ordinary, "family_evidence": {"oniom_gridpoints": []}})["status"] == "BLOCK"


def test_isotope_rate_tool_is_registered_and_requires_complete_cycles():
    reaction_profile = load_mcp_module("servers.reaction_profile")
    names = {tool.name for tool in reaction_profile.tools()}
    assert "reaction_profile_isotope_rates" in names
    with pytest.raises(ValueError, match="molecular_cycles_report_required"):
        reaction_profile.reaction_profile_isotope_rates(
            {"molecular": {"schema_version": "molecular.reaction.v1"}, "pairs": []}
        )
