"""From recorded signed minima + mapped NEBs to directly saved path tables and figures."""

import csv
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_che_candidate_replay import two_positions
from test_kinetic_channel import saddle
from test_mcp_skill_discovery import guide

TOOL = "chem_compute_campaign_plan_followups"


def minima():
    raw = two_positions()
    third = deepcopy(raw["states"][-1])
    third.update(state_id="H_hollow*", delta_static_ev=.03)
    third["static_sources"]["adsorbed"].update(state_id="H_hollow*", artifact_sha256="c" * 64, energy_ev=-115.83)
    third["evidence"][0] = "c" * 64
    raw["states"].insert(0, third)
    raw["reference_stoichiometry"]["H_hollow*"] = {"H2": -.5}
    raw["che_profile"]["counts"]["H_hollow*"] = dict(electrons=1, protons=1)
    return raw


def source(name, digest, barrier=.8, reaction=.04):
    report = saddle()
    h = report["harmonic_barriers"]
    report["qualification_id"] = name
    h["states"]["transition"]["outcar_sha256"] = digest * 64
    for direction, value in (("forward", barrier), ("reverse", barrier-reaction)):
        report[f"{direction}_barrier_ev"] = value
        h[direction].update(electronic_barrier_ev=value, zero_point_corrected_barrier_ev=value,
                            harmonic_free_energy_barrier_ev=value+.03)
    report["reaction_energy_ev"] = h["reaction_harmonic_free_energy_ev"] = reaction
    report["endpoint_comparison"]["reaction_free_energy_ev"] = reaction
    return dict(system_ref="fixture-h", neb_qualification=report)


def test_compare_and_export_named_neb_routes(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(2)

        def call(tool, args):
            return call_mcp_tool(process, tool, args, next(ids))

        hit, = guide("--examples", "复用已存吸附态与过渡态比较候选反应路径", "--limit", "1")
        assert hit["template_kind"] == "recorded"
        scope = guide("--example", hit["id"])["template"]["task"]
        page = scope.pop("snapshot_page")
        scope.pop("since_token")
        table = call("chem_compute_project_free_energy", minima())
        assert table["status"] == "ok"
        inputs = dict(minima=table, first=source("A", "e"), second=source("B", "d"), direct=source("C", "a", .6, .08))
        items = [dict(task_id=k, task_family="periodic_review", gate_status="PASS",
                      system_ref="fixture-h", handoff=v) for k, v in inputs.items()]
        result = call(TOOL, dict(task=dict(scope, items=items)))
        assert not result["failed"]
        scope["since_token"] = result["snapshot_token"]
        a, c = "H*", "H_hollow*"
        mapping = page["inspect"]["kinetic_channel"]
        mapping["pathways"].append(dict(path_id="unknown", states=[a, c], transition_states=[None]))
        task = dict(scope, snapshot_page=page)
        reply = call(TOOL, dict(task=task))
        assert reply["status"] == "ok", reply.get("caveats")
        assert reply["solver_invocations"] == 0
        report = reply["kinetic_channel"]
        via, direct, back, missing = report["pathways"]
        assert report["zero_g_ev"] == pytest.approx(-.01)  # not CHE display at +0.3 V
        assert [row["relative_g_ev"] for row in via["levels"]] == pytest.approx([0, .83, .04, .87, .08])
        assert [row["relative_g_ev"] for row in back["levels"]] == pytest.approx([.08, .87, .04, .83, 0])
        assert back["reaction_free_energy_ev"] == pytest.approx(-.08)
        assert via["levels"][3]["reverse_barrier_ev"] == pytest.approx(.79)
        assert back["levels"][1]["forward_barrier_ev"] == pytest.approx(.79)
        assert direct["levels"][1]["relative_g_ev"] == pytest.approx(.63)
        assert missing["levels"][1]["relative_g_ev"] is None
        assert missing["reaction_free_energy_ev"] == pytest.approx(.08)
        assert missing["status"] == "partial"

        def plot(**params):
            return call("chem_compute_call_tool", dict(
                server="visualization", tool="visualization_scientific_plot",
                arguments=dict(project_root=str(project), **params),
            ))["result"]

        saved = plot(operation="save", path="paths.plot.json", task=task)
        assert saved.get("status") == "saved", saved
        assert saved["kinetic_channel"]["solver_invocations"] == 0
        csv_file = plot(operation="save", path="paths.csv", format="csv", task=task)
        assert csv_file["figure_identity"] == saved["figure_identity"]
        with (project / "paths.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 16
        assert rows[3]["path_id"] == "via" and rows[3]["task_id"] == "second"
        assert rows[3]["snapshot_token"] == scope["since_token"]
        assert float(rows[3]["relative_g_ev"]) == pytest.approx(.87)
        assert rows[-2]["relative_g_ev"] == ""
        doc = plot(operation="load", path="paths.plot.json")["document"]
        series = doc["datasets"][-1]
        assert [p["point_id"] for p in series["points"] if p["point_id"]] == ["0", "2"]
        assert any(p["y"] is None for p in series["points"])
        assert plot(operation="export", path="paths.plot.json", output_stem="paths", formats=["svg"])["status"] == "exported"
        assert (project / "paths.svg").is_file()

        mismatch = deepcopy(task)
        wrong = mismatch["snapshot_page"]["inspect"]["kinetic_channel"]["pathways"][0]
        wrong["transition_states"][0] = "skip"
        bad = call(TOOL, dict(task=mismatch))["kinetic_channel"]["pathways"]
        assert bad[0]["levels"][1]["status"] == "mapped_endpoints_differ"
        assert bad[0]["levels"][1]["relative_g_ev"] is None and bad[1]["status"] == "mapped"
        mapping.pop("zero_state")
        assert "select_one_recorded_zero_state" in str(call(TOOL, dict(task=task)).get("caveats"))
        mapping["zero_state"] = a
        task["since_token"] = "0"*64
        assert plot(operation="save", path="bad.csv", format="csv", task=task)["status"] == "blocked"
        assert not (project / "bad.csv").exists()
