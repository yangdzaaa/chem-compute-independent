"""Prepare and actually consume a read-only fragment from two distinct parent tasks."""

import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from scipy.constants import Boltzmann, electron_volt
from test_che_candidate_replay import two_position_network, two_positions
from test_mcp_skill_discovery import guide
from test_periodic_neb_handoff import receipt


def saddle():
    data = receipt()
    h = data["harmonic_barriers"]
    data["reverse_barrier_ev"] = 0.76
    h["reverse"].update(electronic_barrier_ev=0.76, zero_point_corrected_barrier_ev=0.76,
                        harmonic_free_energy_barrier_ev=0.79)
    data["reaction_energy_ev"] = h["reaction_harmonic_free_energy_ev"] = 0.04
    data["endpoint_comparison"]["reaction_free_energy_ev"] = 0.04
    h["states"]["transition"]["modes"] = [dict(index=1, imaginary=True), dict(index=2, imaginary=False)]
    return data


def test_stdio_merge_two_saved_receipts_into_reviewable_channel(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(root), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    hit, = guide("--examples", "用已存自由能和正逆势垒准备动力学模型", "--limit", "1")
    assert hit["template_kind"] == "recorded"
    task = guide("--example", hit["id"])["template"]["task"]
    page = task.pop("snapshot_page")
    task.pop("since_token")
    selection = page["inspect"]["kinetic_channel"]
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        numbers = count(3)
        table = call_mcp_tool(server, "chem_compute_project_free_energy", two_positions(), next(numbers))
        assert table["che_profile"]["series"][0]["energies_ev"] == pytest.approx([0.29, 0.33])

        def call(**fields):
            return call_mcp_tool(server, hit["tool"], {"task": task | fields}, next(numbers))

        def parent(key, handoff):
            return dict(task_family="periodic_review", task_id=key, handoff=handoff, gate_status="PASS")

        report = saddle()
        report.update(image_ids=["00", "01", "02"], relative_energies_ev=[0, 0.8, 0.04],
                      reaction_coordinates_angstrom=[0, 0.5, 1.0])
        neb = parent("saddle", dict(neb_qualification=report, system_ref="fixture-h"))
        electronic = deepcopy(neb)
        del electronic["handoff"]["neb_qualification"]["harmonic_barriers"]
        failed = call(items=[electronic], detail_ids=["saddle"])["details"]["saddle"]
        assert failed["status"] == "BLOCK" and failed["caveats"] == [
            "harmonic_correction_unavailable:initial_transition_final_frequencies_required"
        ]
        signed = parent("minima", table)
        baseline = call(items=[neb, signed])
        assert baseline["status"] == "ok" and not baseline["failed"]
        token = baseline["snapshot_token"]

        def inspect(opts, since=token):
            return call(since_token=since, snapshot_page=dict(inspect=dict(task_id="saddle", kinetic_channel=opts)))

        missing = inspect({})["kinetic_channel"]
        assert missing["status"] == "needs_mapping" and "direction" in missing["missing"]
        assert missing["observation"]["forward_barrier_ev"] == pytest.approx(0.83)
        path = missing["observation"]["electronic_path"]
        assert path["checked"] and path["transition_coordinate_angstrom"] == 0.5
        assert [path[key + "_image_id"] for key in ("initial", "transition", "final")] == ["00", "01", "02"]
        assert path["forward_barrier_ev"] == 0.8 and path["reverse_barrier_ev"] == 0.76
        assert "item_patch" not in missing
        jobs = []
        for direction in ("forward", "reverse"):
            response = inspect(dict(selection, direction=direction))
            assert response["status"] == "ok", response.get("caveats")
            assert response["solver_invocations"] == response["snapshot_io"]["written_bytes"] == 0
            draft = response["kinetic_channel"]
            assert draft["status"] == "fragment" and "initial" in draft["required"]
            assert draft["reference"]["state_g_ev"] == pytest.approx({"H*": -0.01, "H_bridge*": 0.03})
            assert draft["reference"]["reaction_free_energy_ev"] == pytest.approx(
                0.04 if direction == "forward" else -0.04
            )
            assert draft["reference"]["reactant"] == ("H*" if direction == "forward" else "H_bridge*")
            item = draft["item_patch"]
            assert "gate_status" not in item
            fragment = item.pop("handoff")
            step, = fragment.pop("steps")
            assert "forward_barrier_ev" not in step and "report" not in step["neb"]
            assert "free_energy" not in fragment["periodic_state"]
            network = two_position_network(table)
            network.update(fragment)
            network["steps"][-1] = step
            jobs.append(dict(item, task_id=direction, gate_status="PASS", handoff=network))
        linked = call(since_token=token, changes=jobs, detail_ids=["forward", "reverse"])
        assert linked["reused"] == 2
        for name, forward, reverse in (("forward", 0.83, 0.79), ("reverse", 0.79, 0.83)):
            solved = linked["details"][name]
            assert solved["status"] == "ok", solved["caveats"]
            rate = solved["required_followups"][0]["rates"][-1]
            assert rate["forward_barrier_ev"] == pytest.approx(forward)
            assert rate["reverse_barrier_ev"] == pytest.approx(reverse)
            assert rate["neb_evidence"]["network_forward_source_direction"] == name

        for change in (dict(reference_state="other"), dict(tolerance_ev=0), dict(initial="H_bridge*"),
                       dict(initial="unassigned"), dict(reference_from_task_id="unknown")):
            failed = inspect(selection | change)
            assert failed["status"] == "BLOCK" and "kinetic_channel" not in failed
        old = deepcopy(neb)
        del old["handoff"]["neb_qualification"]["harmonic_barriers"]["states"]["transition"]["modes"]
        replaced = call(since_token=token, changes=[old])
        partial = inspect(selection, replaced["snapshot_token"])["kinetic_channel"]
        assert "steps[0].imaginary_modes" in partial["required"]
        assert "imaginary_modes" not in partial["item_patch"]["handoff"]["steps"][0]


def test_cantera_replays_a_neutral_condition_from_both_saved_parents(tmp_path):
    pytest.importorskip("cantera")
    hit, = guide("--examples", "用已存自由能和正逆势垒准备动力学模型", "--limit", "1")
    task = guide("--example", hit["id"])["template"]["task"]
    page = task.pop("snapshot_page")
    task.pop("since_token")
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        numbers = count(3)
        raw = two_positions()
        del raw["che_profile"]
        table = call_mcp_tool(server, "chem_compute_project_free_energy", raw, next(numbers))

        def call(**fields):
            return call_mcp_tool(server, hit["tool"], {"task": task | fields}, next(numbers))

        common = dict(task_family="periodic_review", gate_status="PASS", system_ref="fixture-h")
        stored = call(items=[
            dict(common, task_id="saddle", handoff=dict(neb_qualification=saddle(), system_ref="fixture-h")),
            dict(common, task_id="minima", handoff=table),
        ])
        selected = call(since_token=stored["snapshot_token"], snapshot_page=page)
        item = selected["kinetic_channel"]["item_patch"]
        model = item["handoff"]
        vacancy = two_position_network(table)["species"]["*"]
        context = {key: vacancy[key] for key in ("temperature_k", "reference_state", "method_profile", "unit")}
        model["steps"].append(dict(
            context, ts="ads", reactants={"H2": 1, "*": 2}, products={"H*": 2},
            forward_barrier_ev=0.72, imaginary_modes=1, connectivity_evidence="synthetic dissociation",
        ))
        model.update(
            initial={"H*": 0, "H_bridge*": 0, "*": 1}, pools={"M": 1}, time_s=200, residual_tolerance_s_inv=1e-8,
            species={"*": vacancy, "H2": dict(
                context, formula="H2", sites={}, charge=0, pressure_bar=2, standard_pressure_bar=2,
                evidence="synthetic two-bar reference", g_ev=0.0,
            )},
            condition_sweep=dict(reservoir_cases=[
                dict(id="lean", activities={"H2": 0.25}, evidence="synthetic ideal gas"),
                dict(id="rich", activities={"H2": 1.0}, evidence="synthetic ideal gas"),
            ]),
        )
        item.update(task_id="grid", gate_status="PASS")
        native = dict(
            common, task_family="microkinetics", task_id="mapped", depends_on=["grid"],
            cantera_from_task=dict(task_id="grid", condition_index=0),
            handoff=dict(cantera_mapped=dict(
                site_density_mol_cm2=2e-9, site_density_ref="fixture density", source="synthetic two-bar comparison",
            )),
        )
        saved = call(since_token=stored["snapshot_token"], changes=[item])
        result = call(since_token=saved["snapshot_token"], changes=[native], detail_ids=["grid", "mapped"])
        grid, mapped = (result["details"][key] for key in ("grid", "mapped"))
        assert grid["status"] == "ok", grid["caveats"]
        assert mapped["status"] == "ok", mapped["caveats"]
        check = mapped["required_followups"][0]["parent_comparison"]
        assert check["gas_partial_pressures_bar"] == {"H2": 0.5}
        assert max(map(abs, check["coverage_difference"].values())) < 1e-7
        assert check["grid_sha256"] == grid["required_followups"][0]["grid_sha256"]

        assert check["periodic_species"] == ["H*", "H_bridge*"]
        assert check["periodic_system_ref"] == "fixture-h"
        # Equilibrium of H2 + 2* <=> 2H* and H* <=> H_bridge*.
        kt = Boltzmann * 300 / electron_volt
        weights = {"*": 1.0, "H*": 0.5 * math.exp(0.01/kt), "H_bridge*": 0.5 * math.exp(-0.03/kt)}
        expected = {key: value/sum(weights.values()) for key, value in weights.items()}
        assert mapped["required_followups"][0]["endpoint"]["coverage"] == pytest.approx(expected, abs=1e-7)
        assert result["reused"] == 3 and result["solver_invocations"] == 1

        # A changed transition correction, even with identical endpoint energies,
        # invalidates both children. It must not hit the prior immutable grid.
        revised = saddle()
        harmonic = revised["harmonic_barriers"]
        harmonic["states"]["transition"]["frequency_correction_ev"] = 0.05
        for name in ("forward", "reverse"):
            harmonic[name]["harmonic_free_energy_barrier_ev"] += 0.01
        changed = dict(common, task_id="saddle", handoff=dict(neb_qualification=revised, system_ref="fixture-h"))
        updated = call(since_token=result["snapshot_token"], changes=[changed], detail_ids=["mapped"])
        comparison = updated["details"]["mapped"]["required_followups"][0]["parent_comparison"]
        assert updated["reused"] == 1 and comparison["grid_sha256"] != check["grid_sha256"]


def test_three_saved_minima_two_named_saddles_share_one_periodic_parent(tmp_path):
    hit, = guide("--examples", "用已存自由能和正逆势垒准备动力学模型", "--limit", "1")
    task = guide("--example", hit["id"])["template"]["task"]
    page = task.pop("snapshot_page")
    task.pop("since_token")
    selection = page["inspect"]["kinetic_channel"]
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        numbers = count(3)
        raw = two_positions()
        third = deepcopy(raw["states"][-1])
        name = "H_hollow*"
        third.update(state_id=name, delta_static_ev=0.03)
        third["static_sources"]["adsorbed"].update(state_id=name, artifact_sha256="c" * 64, energy_ev=-115.83)
        third["evidence"][0] = "c" * 64
        raw["states"].insert(0, third)
        raw["reference_stoichiometry"][name] = {"H2": -0.5}
        raw["che_profile"]["counts"][name] = dict(electrons=1, protons=1)
        table = call_mcp_tool(server, "chem_compute_project_free_energy", raw, next(numbers))
        assert table["status"] == "ok", str(table)[:380]

        def call(**fields):
            return call_mcp_tool(server, hit["tool"], {"task": task | fields}, next(numbers))

        common = dict(task_family="periodic_review", gate_status="PASS", system_ref="fixture-h")
        second = saddle()
        second["qualification_id"] = "second-hop"
        second["harmonic_barriers"]["states"]["transition"]["outcar_sha256"] = "e" * 64
        stored = call(items=[
            dict(common, task_id="saddle", handoff=dict(neb_qualification=saddle(), system_ref="fixture-h")),
            dict(common, task_id="another", handoff=dict(neb_qualification=second, system_ref="fixture-h")),
            dict(common, task_id="minima", handoff=table),
        ])
        assert not stored["failed"]
        token = stored["snapshot_token"]

        def inspect(opts):
            return call(since_token=token, snapshot_page=dict(inspect=dict(task_id="saddle", kinetic_channel=opts)))

        only_one = inspect(selection)
        assert only_one["status"] == "BLOCK" and "periodic_state_set_mismatch" in repr(only_one["caveats"])
        small = inspect(dict(reference_from_task_id="minima"))["kinetic_channel"]
        assert small["status"] == "needs_mapping" and "item_patch" not in small
        assert {row["state_id"] for row in small["reference_options"]["states"]} == {"H*", "H_bridge*", name}
        assert "static_sources" not in repr(small)
        tail = inspect(dict(reference_from_task_id="minima", state_offset=2))["kinetic_channel"]["reference_options"]
        assert tail["state_count"] == 3 and tail["states"] == small["reference_options"]["states"][2:]
        assert tail["next_offset"] is None
        hop = dict(task_id="another", initial="H_bridge*", final=name, ts="other", direction="reverse",
                   tolerance_ev=1e-5)
        signed = inspect(dict(selection, additional_channels=[hop]))
        assert signed["status"] == "ok", signed.get("caveats")
        assert signed["solver_invocations"] == signed["snapshot_io"]["written_bytes"] == 0
        draft = signed["kinetic_channel"]
        item = draft["item_patch"]
        assert item["depends_on"] == ["minima", "saddle", "another"]
        fragment = item.pop("handoff")
        assert set(fragment["periodic_state"]["species"]) == {"H*", "H_bridge*", name}
        network = two_position_network(table)
        network["initial"][name] = 0
        network["steps"][1:] = fragment.pop("steps")
        network.update(fragment)
        job = dict(item, task_id="complete", gate_status="PASS", handoff=network)
        answer = call(since_token=token, changes=[job], detail_ids=["complete"])
        solved = answer["details"]["complete"]
        assert solved["status"] == "ok", solved["caveats"]
        assert answer["reused"] == 3
        rates = solved["required_followups"][0]["rates"]
        assert [step["reaction_ev"] for step in rates[1:]] == pytest.approx([0.04, -0.04])
        assert [step["forward_barrier_ev"] for step in rates[1:]] == pytest.approx([0.83, 0.79])
        for invalid in (dict(ts="hop"), dict(task_id="saddle"), dict(initial="H*")):
            bad = inspect(dict(selection, additional_channels=[hop | invalid]))
            assert bad["status"] == "BLOCK" and "kinetic_channel" not in bad
