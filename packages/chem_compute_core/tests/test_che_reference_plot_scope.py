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
    monkeypatch.setenv(
        "CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path.parent / (tmp_path.name + "-evidence"))
    )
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


def test_two_distinct_path_origins_csv_from_saved_plot(tmp_path, monkeypatch):
    import csv
    import json
    from copy import deepcopy

    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    free = load_mcp_module("project_vasp")._ProjectVaspActions(None).free_energy
    plot = load_mcp_module("servers.visualization").visualization_scientific_plot
    task = nitrogen()
    cfg = task["che_profile"]
    cfg["counts"].pop("H2NO*")
    task["reference_stoichiometry"].pop("H2NO*")
    task["states"].pop()
    cfg["pathways"].pop()
    for i, state in enumerate(deepcopy(task["states"])):
        name = state["state_id"]
        key = "alt-" + name
        state.update(
            state_id=key,
            energy_reference="B",
            delta_static_ev=state["delta_static_ev"] - 9,
            delta_frequency_ev=0.03 + 0.15 * i,
            delta_reference_ev=0.01 + 0.05 * i,
        )
        task["states"].append(state)
        task["reference_stoichiometry"][key] = task["reference_stoichiometry"][name]
        cfg["counts"][key] = cfg["counts"][name]
    cfg["pathways"].append(
        dict(
            path_id="alt",
            steps=[
                dict(step_id="=reverse", stoichiometry={"alt-NO*": 2, "alt-HNO*": -2}),
            ],
        )
    )
    cfg["potential_comparison"] = dict(
        condition_index=0, window_v=[-0.2, 0.6], plot="net_delta_g_ev"
    )
    report = free(task)["che_profile"]
    assert "document" not in report
    assert len(report["potential_comparison"]["document"]["datasets"]) == 2
    expected = {"r0": (-0.5, -0.35), "alt": (0.6, 0.3)}
    for path, values in expected.items():
        cfg["plot_path_id"] = path
        profile = free(task)["che_profile"]
        args = dict(project_root=str(root), path=path + ".plot.json")
        doc = profile["document"]
        doc["title"] = "Edited caption"
        saved = plot(dict(args, operation="save", document=doc))
        assert saved["status"] == "saved", saved
        result = plot(dict(args, operation="export", format="csv", output_stem=path))
        assert result["status"] == "exported", result
        assert result["source_revision"] == saved["sha256"]
        with (root / result["path"]).open() as stream:
            table = list(csv.DictReader(stream))
        assert len(table) == 4
        for start, end, energy in zip(table[::2], table[1::2], values, strict=True):
            assert not start["step_delta_g_ev"] and float(start["relative_g_ev"]) == 0
            assert end["path_id"] == path and end["potential_scale"] == "RHE"
            assert float(end["step_delta_g_ev"]) == pytest.approx(energy)
            assert float(end["relative_g_ev"]) == pytest.approx(energy)
            assert end["figure_identity"] == result["figure_identity"]
        if path == "alt":
            assert json.loads(end["step_id"]) == "=reverse"
            assert float(end["step_static_ev"]) == pytest.approx(1)
            assert float(end["step_frequency_ev"]) == pytest.approx(-0.3)
            assert float(end["step_reference_correction_ev"]) == pytest.approx(-0.1)
            assert float(end["step_electron_shift_ev"]) + float(
                end["step_proton_shift_ev"]
            ) == pytest.approx(-0.3)
    conflict = deepcopy(doc)
    for curve in conflict["datasets"]:
        curve["source"]["analysis_input_identity"]["alt-NO*"]["energy_reference"] = "A"
    args["path"] = "mixed.plot.json"
    assert plot(dict(args, operation="save", document=conflict))["status"] == "saved"
    denied = plot(dict(args, operation="export", format="csv", output_stem="mixed"))
    assert denied["status"] == "blocked" and not (root / "mixed.csv").exists()
    doc["datasets"][-1]["points"][-1]["y"] = 9.0
    args["path"] = "edited.plot.json"
    assert plot(dict(args, operation="save", document=doc))["status"] == "saved"
    denied = plot(dict(args, operation="export", format="csv", output_stem="edited"))
    assert denied["status"] == "blocked" and not (root / "edited.csv").exists()
