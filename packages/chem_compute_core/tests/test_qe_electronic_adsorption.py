"""Project electronic-energy route: real generated QE decks, synthetic receipt values."""

import hashlib
from types import SimpleNamespace

import pytest
from _mcp_router_helpers import load_mcp_module
from chem_compute_md.aimd_local_input import Protocol, render


def test_project_qe_electronic_sources_remain_distinct_from_gibbs(tmp_path, monkeypatch):
    actions = load_mcp_module("project_vasp")._ProjectVaspActions(None)
    registry = load_mcp_module("mcp_tool_registry")
    records = {}

    def prepare(label, energy, symbols, xyz, *, gas=False, cutoff=40, height=12):
        directory = tmp_path / label
        directory.mkdir()
        kinds = {s: dict(mass_amu=12 if s == "C" else 1,
                         potential=dict(path=s+".upf", sha256=("c" if s == "C" else "a")*64)) for s in symbols}
        flags = [False]*3 if gas else [True, True, False]
        protocol = Protocol.model_validate(dict(
            method=dict(engine="qe", kinds=kinds, cutoff_ry=cutoff, density_cutoff_ry=320,
                        kpoints=[1]*3 if gas else [2, 2, 1]),
            geometry=dict(symbols=list(symbols), positions_angstrom=xyz, periodic_boundary_flags=flags,
                          cell_angstrom=[[5, 0, 0], [0, 5, 0], [0, 0, height]]),
            task="single_point", expected_version="6.7", method_ref=label,
        ))
        deck, potentials = render(protocol)
        (directory / "aimd.in").write_text(deck)
        point = dict(
            scf="converged", total_energy_ev=energy, energy_basis="fixed_occupation_total_per_cell",
            periodic_boundary_flags=flags, declared_sampling=protocol.method.sampling(flags),
            verification="stdout_only",
        )
        artifacts = {name: dict(sha256=item.sha256) for name, item in potentials.items()}
        digest = hashlib.sha256(label.encode()).hexdigest()
        artifacts["aimd.in"] = dict(sha256=hashlib.sha256(deck.encode()).hexdigest())
        artifacts["stdout.log"] = dict(sha256=digest)
        records[label] = dict(
            run_id=label, attempt=1, receipt_sha256=digest, state="finished", engine="qe", task="single_point",
            reported_version="6.7", executable={"sha256": "e"*64}, attempt_path=str(directory),
            parsed_trajectory={"qe_single_point": point}, output_artifacts=artifacts,
        )
        return dict(run_id=label, receipt_sha256=digest)

    def status(args):
        assert args["operation"] == "status" and args["project_root"] == str(tmp_path)
        return records[args["run_id"]]

    monkeypatch.setattr(registry, "dispatch_tools", lambda *_: {"md_engine_aimd_run": SimpleNamespace(handler=status)})
    slab = [[0, 0, 4]]
    h2 = [[1, 1, 6], [1, 1, 6.75]]
    gas = prepare("gas", -2., "HH", h2, gas=True)
    layer = prepare("layer", -1.9, "HH", h2)
    row = dict(
        adsorbed=prepare("covered", -12.2, "CHH", slab + h2), support=prepare("bare", -10., "C", slab),
        adsorbate=gas, adsorbate_indices_1based=[2, 3], reference_model="molecule_in_box",
    )

    def invoke(**kwargs):
        return actions.free_energy(dict(project_root=str(tmp_path), states=[{"qe_electronic": row}], **kwargs))

    [result] = invoke()["rows"]
    assert result["quantity"] == "fixed_geometry_adsorption"
    assert result["reference_stoichiometry"] == {"H2": -1}
    assert result["delta_static_ev"] == pytest.approx(-.2) and "delta_g_ev" not in result
    assert "temperature_k" not in result and result["energy_kind"] == "electronic"
    other = dict(row, adsorbed=prepare("other_site", -12.1, "CHH", [*slab, [2, 1, 6], [2, 1, 6.75]]))
    pair = dict(project_root=str(tmp_path), states=[{"qe_electronic": row}, {"qe_electronic": other}])
    assert actions.free_energy(pair)["same_reference_pair"] is True
    other["adsorbate"] = prepare("gas_other_box", -2.01, "HH", h2, gas=True, height=11)
    groups = actions.free_energy(pair)
    assert groups["same_reference_pair"] is False
    assert list(groups["comparison_groups"].values()) == [["covered"], ["other_site"]]
    assert groups["rows"][1]["delta_static_ev"] == pytest.approx(-.09)
    with pytest.raises(ValueError, match="choose_qe_electronic"):
        invoke(temperature_k=298.15)
    row.update(adsorbate=layer)
    with pytest.raises(ValueError, match="qe_molecule_requires"):
        invoke()
    row.update(reference_model="frozen_layer")
    [result] = invoke()["rows"]
    assert result["quantity"] == "frozen_layer_interaction"
    assert result["delta_static_ev"] == pytest.approx(-.3)
    row.update(adsorbate=prepare("deformed", -2., "HH", [[1, 1, 6], [1, 1, 6.9]]))
    with pytest.raises(ValueError, match="requires_unchanged_fragments"):
        invoke()
    row.update(adsorbate=prepare("other", -2., "HH", h2, cutoff=45))
    with pytest.raises(ValueError, match="changed_settings"):
        invoke()
    row.update(adsorbate=layer)
    records["layer"]["output_artifacts"]["H.upf"]["sha256"] = "f"*64
    with pytest.raises(ValueError, match="inconsistent_pseudopotentials"):
        invoke()
