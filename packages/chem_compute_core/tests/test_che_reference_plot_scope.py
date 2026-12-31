"""A resolved branch does not establish a common zero for a state diagram."""

import pytest
from _mcp_router_helpers import load_mcp_module


def nitrogen():
    names = ["NO*", "HNO*", "H2NO*"]
    rows = []
    coeffs = {}
    counts = {}
    for i, name in enumerate(names):
        rows.append(
            dict(
                state_id=name,
                method_profile="test",
                unit="eV",
                temperature_k=325.0,
                reference_state="CHE",
                energy_reference="A" if i < 2 else "B",
                sites={"M": 1},
                charge=0,
                net_formula=name[:-1],
                converged=True,
                imaginary_modes=0,
                delta_static_ev=[0.1, -0.4, -9.3][i],
                delta_frequency_ev=0.03,
                delta_reference_ev=0.01,
                evidence=[f"synthetic-{i}"],
            )
        )
        coeffs[name] = {"NO": -1}
        if i:
            coeffs[name]["H2"] = -i / 2
        counts[name] = dict(electrons=i, protons=i)
    routes = [
        dict(
            path_id=f"r{i}",
            steps=[dict(step_id=f"step{i}", stoichiometry={names[i]: -1, names[i + 1]: 1})],
        )
        for i in range(2)
    ]
    return dict(
        states=rows,
        reference_stoichiometry=coeffs,
        method_profile="test",
        temperature_k=325.0,
        che_profile=dict(
            basis="cumulative_from_common_reference",
            reference_ref="CHE",
            reference=dict(scale="RHE", potential_v=0.0, ph=0.0),
            conditions=[dict(scale="RHE", potential_v=0.15, ph=3.0)],
            counts=counts,
            pathways=routes,
        ),
    )


def test_cross_reference_state_diagram_preserves_comparable_branch(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path.parent / (tmp_path.name + "-evidence")))
    free = load_mcp_module("project_vasp")._ProjectVaspActions(None).free_energy
    plot = load_mcp_module("servers.visualization").visualization_scientific_plot
    task = nitrogen()
    result = free(task)
    profile = result["che_profile"]
    a, b = profile["series"][0]["pathways"]
    assert a["net_delta_g_ev"] == pytest.approx(-0.35)
    assert b["status"] == "unresolved"
    assert "document" not in profile and "figure_identity" not in profile
    assert profile["state_plot"]["blockers"] == ["reaction_reference_mismatch:energy_reference"]
    assert len(result["rows"]) == 3

    # Keep the conflicting state but take it out of the requested reaction.
    # An unselected raw row still shares the state axis, not a named path axis.
    task["che_profile"]["pathways"].pop()
    assert "document" not in free(task)["che_profile"]
    task["che_profile"]["plot_path_id"] = "r0"
    branch = free(task)["che_profile"]
    assert branch["path_plot"]["status"] == "ok"
    args = dict(project_root=str(tmp_path), path="nitrogen.plot.json")
    saved = plot(dict(args, operation="save", document=branch["document"]))
    assert saved["status"] == "saved", saved
    doc = plot(dict(args, operation="load"))["document"]
    assert doc["y_axis"]["unit"] == "eV"
    ref, target = doc["datasets"]
    assert ref["points"][-1]["y"] == pytest.approx(-0.5)
    assert target["points"][-1]["y"] == pytest.approx(-0.35)
    assert set(target["source"]["analysis_input_identity"]) == {"NO*", "HNO*"}

    del task["che_profile"]["plot_path_id"]
    task["states"][2].update(energy_reference="A", delta_static_ev=-0.9)
    restored = free(task)["che_profile"]
    assert restored["document"]["datasets"][0]["points"][-1]["y"] == pytest.approx(-0.56)
