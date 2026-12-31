"""A selected VASP minimum sets shared conventions once, never a missing barrier."""

from copy import deepcopy

import pytest
from _mcp_router_helpers import load_mcp_module
from _mcp_test_helpers import skill_example
from test_che_candidate_replay import item
from test_free_energy_archive import example, frequency


def test_kinetics_reuses_archived_context_without_recopying(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(root))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "data"))
    free = load_mcp_module("project_vasp")._ProjectVaspActions(None).free_energy
    run = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    data = example(root)
    for count, name in enumerate(("one", "two"), 1):
        frequency(root, name, count)
        row = data["states"][count-1]
        del row["delta_frequency_ev"], row["imaginary_modes"]
        # Explicit, independent synthetic graph history. Static checks alone are not a trajectory.
        bonds = [[2, 3]] if count == 1 else [[2, 3], [3, 4]]
        row.update(trajectory=dict(identity="graph_preserved", retain_original_label=True,
                                   initial=dict(bonds=bonds), final=dict(bonds=bonds)),
                   vasp_adsorbate_harmonics=dict(source_dir=name + "-freq"),
                   adsorbate_indices_1based=list(range(3, 3 + count)))
    receipt = free(data)
    assert receipt["status"] == "ok", receipt.get("unavailable_states")
    scope = dict(task_family="bridge_batch", project_id="test", batch_ref="surface",
                 source_ref="synthetic", changes_only=True)
    initial = run(dict(task=dict(scope, items=[item("minima", receipt)])))
    assert initial["failed"] == 0, initial.get("rows")
    scope["since_token"] = initial["snapshot_token"]
    tool = "chem_compute_campaign_plan_followups"
    model = skill_example("chem-reaction-kinetics", tool, case="adsorption-che-grid")["task"]["handoff"]
    model["periodic_state"] = dict(system_ref="surface", selected_species=["H*"])
    del model["species"]["H*"]
    model["che"].update(reference_ref="CHE", potential_reference_v=0., ph_reference=0.)
    model["che"]["convention"]["potential_reference_scale"] = "RHE"
    model.pop("steady_review")
    model["condition_sweep"] = dict(potentials_v=[0.], ph_values=[0.])
    model["page"] = dict(limit=1, detail="full")

    def child(key, network):
        return dict(item(key, network, "microkinetics", ["minima"]), reference_from_task_id="minima")

    compact = deepcopy(model)
    compact["inherit_periodic_context"] = True
    for entry in [*compact["species"].values(), *compact["steps"]]:
        for field in ("temperature_k", "unit", "method_profile", "reference_state"):
            del entry[field]
    controls = compact["che"]
    for field in ("temperature_k", "reference_ref", "potential_reference_v", "ph_reference"):
        del controls[field]
    del controls["convention"]["potential_reference_scale"]
    jobs = [child("full", model), child("short", compact)]
    for key in ["no-barrier", "temperature", "unit", "wrong-origin", "no-opt-in"]:
        bad = deepcopy(compact)
        if key == "no-barrier":
            del bad["steps"][0]["forward_barrier_ev"]
        elif key == "temperature":
            bad["steps"][0]["temperature_k"] = 350
        elif key == "unit":
            bad["species"]["H2"]["unit"] = "kJ/mol"
        elif key == "wrong-origin":
            bad["che"]["potential_reference_v"] = .15
            bad["che"]["convention"]["potential_reference_scale"] = "RHE"
        else:
            del bad["inherit_periodic_context"]
        jobs.append(child(key, bad))
    original = deepcopy(jobs)
    result = run(dict(task=dict(scope, changes=jobs, detail_ids=[job["task_id"] for job in jobs])))
    assert jobs == original
    outcomes = result["details"]
    for key in ("full", "short"):
        assert outcomes[key]["status"] == "ok", outcomes[key].get("caveats")
    assert all(outcomes[job["task_id"]]["status"] == "BLOCK" for job in jobs[2:])
    full, = outcomes["full"]["required_followups"]
    short, = outcomes["short"]["required_followups"]
    assert short == full  # Identical page provenance also permits cross-page stitching.
    assert short["periodic_state"]["free_energy"] == receipt
    assert short["condition_context"]["reference_state"] == "CHE"
    same = run(dict(task=dict(scope, since_token=result["snapshot_token"], snapshot_page=dict(inspect=dict(
        task_id="full", kinetic_sweep=dict(axis="potential_v", species="H*", metric="coverage", page_ids=["short"]),
    )))))
    assert same["solver_invocations"] == same["snapshot_io"]["written_bytes"] == 0
    assert same["kinetic_sweep"]["duplicate_indices"] == [0]
    row, = short["conditions"]
    assert row["status"] == "evaluated"
    step = row["prediction"]["rates"][0]
    assert step["reaction_ev"] == pytest.approx(receipt["rows"][0]["delta_g_ev"])
    assert step["forward_barrier_ev"] == .65
