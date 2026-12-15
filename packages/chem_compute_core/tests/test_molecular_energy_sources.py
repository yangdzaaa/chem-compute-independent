from servers.reaction_profile import reaction_profile_energy_table


def test_layer_selection_and_incomparable_references():
    def table(*nodes):
        return reaction_profile_energy_table({"nodes": list(nodes)})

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
    assert table(cp, oniom)["status"] == "BLOCK"
    assert table({**ordinary, "energy_scope": "qmmm"})["status"] == "BLOCK"
    assert table({**ordinary, "family_evidence": {"oniom_gridpoints": []}})["status"] == "BLOCK"
