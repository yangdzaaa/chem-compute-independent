import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import skill_example
from jsonschema import validate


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
    schema = next(tool.input_schema for tool in reaction_profile.tools()
                  if tool.name == "reaction_profile_isotope_rates")
    assert schema["properties"]["rate_model"]["default"] == "classical_eyring"
    assert schema["properties"]["rate_model"]["enum"] == ["classical_eyring", "wigner"]
    for skill in ("chem-gaussian-real-compute-runbook", "chem-orca"):
        validate(
            skill_example(skill, "reaction_profile_isotope_rates", case="irc_isotopes_wigner")[
                "arguments"
            ],
            schema,
        )
    with pytest.raises(ValueError, match="molecular_cycles_report_required"):
        reaction_profile.reaction_profile_isotope_rates(
            {"molecular": {"schema_version": "molecular.reaction.v1"}, "pairs": []}
        )


def test_isotope_rate_wigner_is_explicit_and_bounded(monkeypatch):
    reaction_profile = load_mcp_module("servers.reaction_profile")
    from chem_compute_campaign import molecular_kinetics

    def fake_transient(_request):
        return {
            "rates": [{
                "reactant": "reactant", "product": "product", "ts": "ts",
                "forward_barrier_ev": 1.0, "reverse_barrier_ev": 0.8,
                "forward_s_inv": 2.0, "reverse_s_inv": 3.0,
            }]
        }

    monkeypatch.setattr(molecular_kinetics, "molecular_transient", fake_transient)

    def run(frequency):
        def conformer(species, masses, *, imaginary=None):
            row = {
                "species": species, "isotope_masses_amu": masses, "degeneracy": 1,
                "state": [0, 2],
            }
            if imaginary is not None:
                row["imaginary_cm1"] = [imaginary]
                row["irc"] = {
                    "atomnos": [6],
                    "records": {
                        "reactant": {"bonds": [[0, 0]], "stereo_sign": 1},
                        "product": {"bonds": [[0, 0]], "stereo_sign": 1},
                    },
                }
            return row

        def case(case_id, mass):
            return {
                "id": case_id, "status": "complete", "engine": "gaussian",
                "conditions": {"temperature_k": 298.15},
                "reactions": [{
                    "ts": "ts", "reactants": ["reactant"], "products": ["product"],
                }],
                "conformers": [
                    conformer("reactant", [12.0, mass]),
                    conformer("product", [12.0, mass]),
                    conformer("ts", [12.0, mass], imaginary=frequency),
                ],
            }

        return {
            "schema_version": "molecular.cycles.v1", "analysis_id": "wigner-test",
            "runs": [case("light", 1.008), case("heavy", 2.014)],
        }

    classical = reaction_profile.reaction_profile_isotope_rates({
        "molecular": run(-100.0),
        "pairs": [{"numerator": "light", "denominator": "heavy"}],
    })
    assert classical["status"] == "ok"
    assert classical["rate_model"] == "classical_eyring"

    wigner = reaction_profile.reaction_profile_isotope_rates({
        "molecular": run(-100.0), "rate_model": "wigner",
        "pairs": [{"numerator": "light", "denominator": "heavy"}],
    })
    assert wigner["status"] == "ok"
    assert wigner["rate_model"] == "wigner"
    compared = wigner["comparisons"][0]
    assert compared["rates"][0]["forward"]["rate_ratio"] == pytest.approx(1.0)
    assert compared["rates"][0]["forward"]["numerator_s_inv"] > 2.0
    assert compared["rates"][0]["forward"]["numerator_s_inv"] == pytest.approx(
        2.0 * compared["rates"][0]["forward_wigner_factor"]
    )
    assert compared["rates"][0]["wigner"]["numerator_imaginary_cm1"] == 100.0

    blocked = reaction_profile.reaction_profile_isotope_rates({
        "molecular": run(-500.0), "rate_model": "wigner",
        "pairs": [{"numerator": "light", "denominator": "heavy"}],
    })
    assert blocked["status"] == "BLOCK"
    assert blocked["comparisons"][0]["reason"] == (
        "wigner_dimensionless_frequency_outside_low_order_boundary"
    )
