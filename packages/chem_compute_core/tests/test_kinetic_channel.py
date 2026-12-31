"""Prepare and actually consume a read-only fragment from two distinct parent tasks."""

from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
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
        neb = parent("saddle", dict(neb_qualification=report, system_ref="fixture-h"))
        signed = parent("minima", table)
        baseline = call(items=[neb, signed])
        assert baseline["status"] == "ok" and not baseline["failed"]
        token = baseline["snapshot_token"]

        def inspect(opts, since=token):
            return call(since_token=since, snapshot_page=dict(inspect=dict(task_id="saddle", kinetic_channel=opts)))

        missing = inspect({})["kinetic_channel"]
        assert missing["status"] == "needs_mapping" and "direction" in missing["missing"]
        assert missing["observation"]["forward_barrier_ev"] == pytest.approx(0.83)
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
