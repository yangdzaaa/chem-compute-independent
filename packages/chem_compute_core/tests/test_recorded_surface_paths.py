"""From recorded signed minima + mapped NEBs to directly saved path tables and figures."""

import csv
import json
from copy import deepcopy
from itertools import count, pairwise

import numpy as np
import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from scipy.constants import Boltzmann, Planck, electron_volt
from scipy.linalg import expm
from test_che_candidate_replay import two_position_network, two_positions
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
        # Exercise the original absolute TS receipt as well as linked NEBs.
        legacy = skill_example("chem-reaction-kinetics", TOOL, case="fast-isomerization")
        data = legacy["task"]["handoff"]
        data["free_energy"] = call("chem_compute_project_free_energy", skill_example(
            "chem-reaction-kinetics", "chem_compute_project_free_energy", case="fast-isomerization-free-energies",
        ))
        data["sample_times_s"] = [0, 1e-25, 1e-10]
        receipt = call(TOOL, legacy)
        assert receipt["status"] == "ok", receipt.get("caveats")
        old, = receipt["required_followups"]
        kf, kr = Boltzmann * 300 / Planck * np.exp(-np.array([.20, .18]) * electron_volt / (Boltzmann * 300))
        assert old["time_s"] == 1 and len(old["history"]) == 3
        for row in old["history"]:
            expected = -np.expm1(-row["time_s"] * (kf+kr)) * kf / (kf+kr)
            assert row["coverage"]["B"] == pytest.approx(expected, rel=1e-12, abs=0)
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
        assert "kinetic_fragment" not in missing
        compare_rates(call, scope, [via, direct, back])
        compare_closed(call, scope, [via, direct, back])


def test_minima_only_snapshot_partial_paths_without_dummy_neb(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(2)

        def call(tool, args):
            return call_mcp_tool(process, tool, args, next(ids))

        inputs = minima()
        for i, state in enumerate(inputs["states"]):
            sources = state["static_sources"]
            state["evidence"][:3] = ["f"*64]
            for label, point in (("ads", sources["adsorbed"]), ("slab", sources["support"]),
                                 ("gas", sources["references"]["H2"])):
                frame = f"{label}-{i}" if label != "gas" else label
                point.update(artifact_sha256="f"*64, frame_id=frame)
                state["evidence"].append(frame)
        table = call("chem_compute_project_free_energy", inputs)
        assert table["status"] == "ok", table.get("caveats")
        scope = dict(task_family="bridge_batch", project_id="test", batch_ref="minima-only",
                     source_ref="synthetic", changes_only=True)
        item = dict(task_id="minima", task_family="periodic_review", gate_status="PASS",
                    system_ref="fixture-h", handoff=table)
        snapshot = call(TOOL, dict(task=dict(scope, items=[item])))
        assert not snapshot["failed"]
        mapping = dict(pathways=[
            dict(path_id="via", states=["H*", "H_bridge*", "H_hollow*"], transition_states=[None, None]),
            dict(path_id="unmeasured", states=["H*", "H_side*"], transition_states=[None]),
        ])
        task = dict(scope, since_token=snapshot["snapshot_token"],
                    snapshot_page=dict(inspect=dict(task_id="minima", kinetic_channel=mapping)))
        reply = call(TOOL, dict(task=task))
        assert reply["status"] == "ok", reply.get("caveats")
        report = reply["kinetic_channel"]
        assert report["basis"] == "signed_minima_only" and report["status"] == "partial"
        via, missing = report["pathways"]
        assert missing["reason"] == "missing_minima" and missing["missing_states"] == ["H_side*"]
        assert via["reaction_free_energy_ev"] == pytest.approx(.08)
        assert [p["relative_g_ev"] for p in via["levels"][::2]] == pytest.approx([0, .04, .08])
        assert all(p["relative_g_ev"] is None for p in via["levels"][1::2])
        args = dict(operation="save", project_root=str(project), path="minima.csv", task=task, format="csv")
        saved = call("chem_compute_call_tool", dict(
            server="visualization", tool="visualization_scientific_plot", arguments=args,
        ))["result"]
        assert saved["status"] == "saved"
        with (project / "minima.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 6 and rows[-1]["reason"] == "missing_minima"
        assert rows[1]["forward_barrier_ev"] == rows[1]["reverse_barrier_ev"] == ""
        assert rows[1]["relative_g_ev"] == "" and float(rows[1]["reaction_free_energy_ev"]) == pytest.approx(.04)
        for row in rows[:5:2]:
            terms = json.loads(row["static_components"])
            idx = next(i for i, state in enumerate(inputs["states"]) if state["state_id"] == row["name"])
            assert [t["frame_id"] for t in terms] == [f"ads-{idx}", f"slab-{idx}", "gas"]
            assert [t["coefficient"] for t in terms] == [1, -1, -.5]
            assert sum(t["energy_ev"] * t["coefficient"] for t in terms) == pytest.approx(float(row["delta_static_ev"]))
        assert report["common_support_frame"] is False
        mapping["reference_state"] = "incompatible"
        assert "kinetic_channel_context_mismatch" in str(call(TOOL, dict(task=task)).get("caveats"))
        mapping.pop("reference_state")
        mapping["ts"] = "unbound"
        assert "requires_NEB_parent" in str(call(TOOL, dict(task=task)).get("caveats"))


def compare_rates(call, scope, routes):
    jobs = []
    for route in routes:
        fragment = route["kinetic_fragment"]
        patch = deepcopy(fragment["item_patch"])
        link = patch.pop("handoff")
        assert "free_energy" not in link["periodic_state"]
        assert all("forward_barrier_ev" not in step and "report" not in step["neb"] for step in link["steps"])
        # Explicit site inventory, initial state, adsorption and CHE conditions.
        model = two_position_network({})
        model["sample_times_s"] = [0, .001, .5]
        model["initial"] = {"*": 1, "H*": 0, "H_hollow*": 0}
        if route["path_id"] != "direct":
            model["initial"]["H_bridge*"] = 0
        model["steps"] = model["steps"][:1] + link.pop("steps")
        jobs.append(dict(patch, task_id="predict-" + route["path_id"], gate_status="PASS", handoff=model | link))
    result = call(TOOL, dict(task=dict(scope, changes=jobs, detail_ids=[j["task_id"] for j in jobs])))
    assert result["status"] == "ok" and not result["failed"], {k: x.get("caveats") for k, x in result["details"].items()}
    assert result["reused"] == 4
    kt = Boltzmann * 300 / electron_volt

    def rate(barrier):
        return Boltzmann * 300 / Planck * np.exp(-barrier / kt)

    analytical = {}
    for job in jobs:
        name = job["task_id"]
        prediction, = result["details"][name]["required_followups"]
        direct = name == "predict-direct"
        assert ("H_bridge*" not in prediction["species"]) == direct
        assert len(prediction["periodic_state"]["free_energy"]["rows"]) == 3
        # Independent solution at 1 s, not an equilibrium or steady-state assertion.
        barriers = [(.66, .65)] + ([(.63, .55)] if direct else [(.83, .79), (.83, .79)])
        size = len(barriers) + 1
        matrix = np.zeros((size, size))
        for i, (fwd, rev) in enumerate(barriers):
            matrix[i:i+2, i:i+2] += [[-rate(fwd), rate(rev)], [rate(fwd), -rate(rev)]]
        expected = expm(matrix)[:, 0]
        early = expm(.001 * matrix)[:, 0]
        # Only adsorption exchanges with H+ and e. Net production equals
        # the vacancy derivative; cumulative production is vacancy change.
        analytical[name] = early[-1], (matrix @ early)[0], early[0] - 1
        names = ["*", "H*"] + ([] if direct else ["H_bridge*"]) + ["H_hollow*"]
        assert prediction["coverage"] == pytest.approx(dict(zip(names, expected, strict=True)), abs=1e-8)
        for step in prediction["rates"]:
            assert step["forward_s_inv"] == pytest.approx(rate(step["forward_barrier_ev"]))
            assert step["reverse_s_inv"] == pytest.approx(rate(step["reverse_barrier_ev"]))


    hit, = guide("--examples", "对比已保存的动力学单点速率与覆盖度", "--limit", "1")
    assert hit["template_kind"] == "recorded"
    inspect = guide("--example", hit["id"])["template"]["task"]["snapshot_page"]["inspect"]
    requested = inspect["kinetic_channel"]["prediction"]

    def read(saved):
        return call(TOOL, dict(task=dict(scope, since_token=saved["snapshot_token"], snapshot_page=dict(inspect=inspect))))

    view = read(result)
    assert view["status"] == "ok", view.get("caveats")
    assert view["solver_invocations"] == view["snapshot_io"]["written_bytes"] == 0
    review = view["kinetic_channel"]
    assert review["conditions"]["temperature_k"] == 300
    assert review["conditions"]["potential_v"] == pytest.approx(.02)
    assert review["conditions"]["potential_scale"] == "SHE"
    assert review["conditions"]["time_s"] == 1
    assert review["surface"]["H_hollow*"]["candidate_minus_baseline"] == pytest.approx(.01799183 - .00078725, abs=1e-8)
    assert review["surface"]["H_bridge*"]["candidate"] is None
    assert review["surface"]["H_bridge*"]["candidate_minus_baseline"] is None
    assert review["channels"]["hop"]["candidate"] is None
    direct = review["channels"]["skip"]["candidate"]
    assert direct["neb_task_id"] == "direct"
    assert direct["forward_s_inv"] == pytest.approx(rate(.63))
    assert direct["forward_flux_per_site_s"] == pytest.approx(rate(.63) * .39720631)
    assert "free_energy" not in repr(review)
    requested.update(time_s=.001, reservoirs=["H+", "e"])
    earlier = read(result)
    assert earlier["status"] == "ok", earlier.get("caveats")
    assert earlier["solver_invocations"] == 0
    sampled = earlier["kinetic_channel"]
    assert sampled["conditions"]["time_s"] == .001
    for team, job_id in (("baseline", "predict-via"), ("candidate", "predict-direct")):
        amount, production, cumulative = analytical[job_id]
        assert sampled["surface"]["H_hollow*"][team] == pytest.approx(amount, abs=1e-9)
        for reservoir in ["H+", "e"]:
            exchange = sampled["reservoirs"][reservoir]
            assert exchange["net_production_per_site_s"][team] == pytest.approx(production, rel=1e-7)
            assert exchange["net_yield_per_site"][team] == pytest.approx(cumulative, abs=1e-9)
            assert exchange["net_yield_per_site"][team] < 0
    assert sampled["channels"]["skip"]["candidate"]["flux_status"] == "not_recorded_at_sample"
    assert "net_flux_per_site_s" not in sampled["channels"]["skip"]["candidate"]
    requested.pop("time_s")
    terminal = read(result)["kinetic_channel"]["reservoirs"]["H+"]
    assert terminal["net_yield_per_site"]["candidate"] == pytest.approx(.58480186 - 1, abs=1e-8)
    alternate = deepcopy(jobs[1])
    alternate["task_id"] = "different-condition"
    alternate["handoff"]["che"]["potential_v"] = .12
    replacement = call(TOOL, dict(task=dict(scope, since_token=result["snapshot_token"], changes=[alternate])))
    requested["compare_task_id"] = alternate["task_id"]
    changed = read(replacement)["kinetic_channel"]
    assert "potential_v" in changed["mismatches"]
    assert changed["surface"]["H_hollow*"]["candidate_minus_baseline"] is None
    assert changed["reservoirs"]["H+"]["net_yield_per_site"]["candidate_minus_baseline"] is None
    # Selecting a subset cannot hide a hand-entered replacement or another basis.
    errors = {
        "omitted": "unselected_periodic_species_in_network",
        "invented": "periodic_state_set_mismatch",
        "duplicate": "provide_one_periodic_energy_source",
        "basis": "periodic_che_reference_mismatch",
    }
    rejects = []
    for key in errors:
        job = deepcopy(next(j for j in jobs if j["task_id"] == "predict-direct"))
        model = job["handoff"]
        link = model["periodic_state"]
        if key == "omitted":
            model["species"]["H_bridge*"] = {"g_ev": 0}
        elif key == "invented":
            link["selected_species"].append("unseen")
        elif key == "duplicate":
            link["species"] = link["selected_species"]
        else:
            model["che"]["ph_reference"] = 2
        rejects.append(dict(job, task_id=key))
    failures = call(TOOL, dict(task=dict(scope, since_token=result["snapshot_token"], changes=rejects, detail_ids=list(errors))))
    for key, issue in errors.items():
        assert issue in str(failures["details"][key]["caveats"])


def compare_closed(call, scope, routes):
    jobs = []
    for route in routes:
        patch = deepcopy(route["kinetic_fragment"]["item_patch"])
        handoff = patch["handoff"]
        initial = {"H*": 1, "H_hollow*": 0}
        if route["path_id"] != "direct":
            initial["H_bridge*"] = 0
        alternative = route["kinetic_fragment"]["closed_alternative"]
        assert alternative["reservoir_exchange"] is False
        handoff.update(model=alternative["model"], initial=initial, time_s=.002,
                       sample_times_s=[0, .0001, .001, .002] if route["path_id"] == "direct"
                       else [0, .0001, .0015, .002])
        jobs.append(dict(patch, task_id="closed-" + route["path_id"], gate_status="PASS"))
    result = call(TOOL, dict(task=dict(scope, changes=jobs, detail_ids=[job["task_id"] for job in jobs])))
    assert result["status"] == "ok", {k: x.get("caveats") for k, x in result["details"].items()}

    def rate(barrier):
        return Boltzmann * 300 / Planck * np.exp(-barrier * electron_volt / (Boltzmann * 300))

    direct, = result["details"]["closed-direct"]["required_followups"]
    assert direct["type"] == "closed_single_site_transient"
    k1, k2 = rate(.63), rate(.55)
    expected = k1 / (k1 + k2) * (1 - np.exp(-.002 * (k1 + k2)))
    assert direct["coverage"] == pytest.approx({"H*": 1-expected, "H_hollow*": expected})
    assert [row["time_s"] for row in direct["history"]] == [0, .0001, .001, .002]
    for row in direct["history"]:
        fraction = -np.expm1(-row["time_s"] * (k1+k2)) * k1 / (k1+k2)
        assert row["coverage"]["H_hollow*"] == pytest.approx(fraction, abs=1e-13)
        assert row["residual_s_inv"] == pytest.approx(abs((1-fraction)*k1 - fraction*k2), abs=1e-12)
    assert direct["history"][-1]["coverage"] == direct["coverage"]
    assert direct["rates"][0]["net_flux_per_site_s"] == pytest.approx(k1*(1-expected)-k2*expected)
    assert direct["rates"][0]["neb_evidence"]["qualification_id"] == "C"
    assert "reservoir_activities" not in direct
    f, r = rate(.83), rate(.79)
    generator = np.array([[-f, r, 0], [f, -f-r, r], [0, f, -r]])
    closed = expm(.002 * generator)[:, 0]
    for name in ("closed-via", "closed-back"):
        prediction, = result["details"][name]["required_followups"]
        assert prediction["coverage"] == pytest.approx(dict(zip(
            ["H*", "H_bridge*", "H_hollow*"], closed, strict=True,
        )), abs=1e-12)
        assert prediction["temperature_k"] == 300
        assert prediction["periodic_state"]["system_ref"] == "fixture-h"

    pair = dict(compare_task_id="closed-direct", surface=["H_hollow*", "H_bridge*"], channels=["next", "skip"])
    inspect = dict(task_id="closed-via", kinetic_channel=dict(prediction=pair))
    replay = call(TOOL, dict(task=dict(scope, since_token=result["snapshot_token"], snapshot_page=dict(inspect=inspect))))
    assert replay["status"] == "ok", replay.get("caveats")
    assert replay["solver_invocations"] == replay["snapshot_io"]["written_bytes"] == 0
    contrast = replay["kinetic_channel"]
    assert contrast["status"] == "matched_conditions"
    assert contrast["surface_basis"] == "fraction_of_closed_single_site_population"
    assert contrast["surface"]["H_hollow*"]["candidate_minus_baseline"] == pytest.approx(expected - closed[-1])
    assert contrast["surface"]["H_bridge*"]["candidate"] is None
    assert "reservoir_activities" not in contrast["conditions"]
    assert contrast["channels"]["next"]["baseline"]["reactant"] == "H_hollow*"
    assert contrast["channels"]["skip"]["candidate"]["net_flux_per_site_s"] == pytest.approx(k1*(1-expected)-k2*expected)

    pair["time_s"] = .0001
    early = call(TOOL, dict(task=dict(scope, since_token=result["snapshot_token"], snapshot_page=dict(inspect=inspect))))
    report = early["kinetic_channel"]
    assert early["solver_invocations"] == 0 and report["conditions"]["time_s"] == .0001
    left = expm(.0001 * generator)[:, 0][-1]
    right = direct["history"][1]["coverage"]["H_hollow*"]
    assert report["surface"]["H_hollow*"]["candidate_minus_baseline"] == pytest.approx(right - left)
    assert report["channels"]["skip"]["candidate"]["net_flux_per_site_s"] == pytest.approx(k1*(1-right)-k2*right)
    pair["time_s"] = .001
    absent = call(TOOL, dict(task=dict(scope, since_token=result["snapshot_token"], snapshot_page=dict(inspect=inspect))))
    assert "time_not_recorded:closed-via" in str(absent.get("caveats"))

    errors = {
        "initial": "invalid_initial_site_balance",
        "unordered": "ordered_sample_times_within_horizon_required",
        "missing": "closed_hops_require_signed_parent_and_every_neb_link",
        "duplicate": "neb_context_or_direction_mismatch",
        "multisite": "closed_hops_require_one_occupied_site",
    }
    # Independently review a two-site table. It is not a single-site hopping model.
    raw = minima()
    for row in raw["states"]:
        row["sites"]["M"] = 2
    table = call("chem_compute_project_free_energy", raw)
    assert table["status"] == "ok"
    invalid = [dict(task_id="double", task_family="periodic_review", gate_status="PASS",
                    system_ref="fixture-h", handoff=table)]
    for name in errors:
        job = deepcopy(jobs[1])
        if name == "initial":
            job["handoff"]["initial"]["H*"] = .9
        elif name == "unordered":
            job["handoff"]["sample_times_s"] = [.001, .0001]
        elif name == "missing":
            job.pop("neb_from_task_ids")
        elif name == "duplicate":
            job["handoff"]["steps"][0]["forward_barrier_ev"] = .5
        else:
            job["reference_from_task_id"] = "double"
            job["depends_on"] = ["double", "direct"]
        invalid.append(dict(job, task_id=name))
    rejected = call(TOOL, dict(task=dict(scope, since_token=result["snapshot_token"], changes=invalid, detail_ids=list(errors))))
    for name, issue in errors.items():
        assert issue in str(rejected["details"][name]["caveats"])


def test_withdrawn_frame_removes_only_linked_routes_and_predictions(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(2)

        def call(tool, /, **args):
            return call_mcp_tool(process, tool, args, next(ids))

        scope = skill_example("chem-reaction-kinetics", TOOL, case="recorded-surface-paths")["task"]
        page = scope.pop("snapshot_page")
        scope.pop("since_token")
        q = minima()
        q["che_profile"]["pathways"] = [
            dict(path_id=path["path_id"], steps=[
                dict(step_id=f"step{i}", stoichiometry={a: -1, b: 1})
                for i, (a, b) in enumerate(pairwise(path["states"]))
            ]) for path in page["inspect"]["kinetic_channel"]["pathways"]
        ]
        for state in q["states"]:
            state["converged"] = True
            frame = "other" if state["state_id"] == "H_bridge*" else "retained"
            point = state["static_sources"]["references"]["H2"]
            point["frame_id"] = frame
            state["evidence"].append(frame)
            if frame == "other":
                withdrawn = point

        def table():
            return call("chem_compute_project_free_energy", **q)

        inputs = dict(minima=table(), first=source("A", "e"), second=source("B", "d"), direct=source("C", "a", .6, .08))
        items = [dict(task_id=k, task_family="periodic_review", gate_status="PASS",
                      system_ref="fixture-h", handoff=v) for k, v in inputs.items()]
        first = call(TOOL, task=dict(scope, items=items))
        view = call(TOOL, task=dict(scope, since_token=first["snapshot_token"], snapshot_page=page))
        jobs = []
        for path in view["kinetic_channel"]["pathways"][:2]:
            patch = path["kinetic_fragment"]["item_patch"]
            initial = dict.fromkeys(patch["handoff"]["periodic_state"]["selected_species"], 0)
            initial["H*"] = 1
            patch["handoff"].update(model="closed", initial=initial, time_s=.002)
            jobs.append(dict(patch, task_id="closed-" + path["path_id"], gate_status="PASS"))
        details = [job["task_id"] for job in jobs]
        prior = call(TOOL, task=dict(scope, since_token=first["snapshot_token"], changes=jobs, detail_ids=details))
        assert not prior["failed"]
        withdrawn["acceptance_withdrawn"] = True
        updated = table()
        assert updated["status"] == "partial"
        items[0]["handoff"] = updated
        after = call(TOOL, task=dict(scope, since_token=prior["snapshot_token"], changes=items[:1], detail_ids=details))
        assert after["details"]["closed-via"]["status"] == "BLOCK"
        assert not after["details"]["closed-via"]["required_followups"]
        direct = after["details"]["closed-direct"]["required_followups"][0]
        assert direct["coverage"] == prior["details"]["closed-direct"]["required_followups"][0]["coverage"]
        task = dict(scope, since_token=after["snapshot_token"], snapshot_page=page)
        report = call(TOOL, task=task)
        assert report["solver_invocations"] == 0
        via, direct, back = report["kinetic_channel"]["pathways"]
        assert direct["status"] == "mapped" and direct["levels"][1]["relative_g_ev"] == pytest.approx(.63)
        for path in (via, back):
            assert "levels" not in path and "kinetic_fragment" not in path
            assert path["state_issues"] == {"H_bridge*": "reference_acceptance_withdrawn"}

        for suffix in ("plot.json", "csv"):
            args = dict(operation="save", project_root=str(project), task=task, path="new." + suffix)
            if suffix == "csv":
                args["format"] = "csv"
            saved = call("chem_compute_call_tool", server="visualization", tool="visualization_scientific_plot",
                         arguments=args)["result"]
            assert saved["status"] == "saved"
        with (project / "new.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 5
        assert all(row["snapshot_token"] == after["snapshot_token"] for row in rows)
        for row in (rows[0], rows[-1]):
            assert row["relative_g_ev"] == row["forward_barrier_ev"] == ""
            assert json.loads(row["reference_impacts"])[0]["frame_id"] == "other"
        assert float(rows[2]["relative_g_ev"]) == pytest.approx(.63)
        document = json.loads((project / "new.plot.json").read_text())
        dataset, = document["datasets"]
        assert dataset["label"] == "direct"
