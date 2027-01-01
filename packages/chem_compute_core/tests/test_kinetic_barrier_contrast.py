"""Read a finite barrier perturbation as a paired prediction, not a rate-control derivative."""

import csv
import io
import json
import math
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from scipy.constants import Boltzmann, electron_volt
from test_kinetic_sweep_report import page


@pytest.fixture
def project_session(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        numbers = count(3)

        def invoke(task):
            return call_mcp_tool(server, "chem_compute_campaign_plan_followups", dict(task=task), next(numbers))

        def save(path, **fields):
            args = dict(operation="from_kinetic_sweep", project_root=str(project), path=path, **fields)
            request = dict(server="visualization", tool="visualization_scientific_plot", arguments=args)
            return call_mcp_tool(server, "chem_compute_call_tool", request, next(numbers))["result"]

        yield invoke, save


def test_recorded_barrier_contrast_matches_conditions_not_row_numbers(project_session, tmp_path):
    invoke, save = project_session

    scope = dict(task_family="bridge_batch", project_id="test", batch_ref="contrast",
                 source_ref="synthetic", changes_only=True)
    base, alternative, tail, drift = [
        page(name, start, limit) for name, start, limit in (
            ("base", 0, 6), ("hypothesis", 0, 2), ("more", 2, 4), ("drift", 0, 6),
        )
    ]
    for item in [base, alternative, tail, drift]:
        data = item["handoff"]
        data["time_s"] = 0.001
        data.pop("sample_times_s", None)
        if item is not base:
            data["steps"][0]["forward_barrier_ev"] += 0.04
            data["condition_sweep"].update(potentials_v=[0, -0.03, 0.08], ph_values=[2, 0])
    drift["handoff"]["time_s"] *= 2
    stored = invoke(dict(scope, items=[base, alternative, tail, drift]))
    token = stored["snapshot_token"]

    def inspect(**opts):
        selection = dict(axis="potential_v", metric="coverage", species="H*", include_table=True)
        request = dict(task_id="base", kinetic_sweep=selection | opts)
        reply = invoke(dict(scope, since_token=token, snapshot_page=dict(inspect=request)))
        assert reply["status"] == "ok", reply.get("caveats")
        assert reply["solver_invocations"] == reply["snapshot_io"]["written_bytes"] == 0
        return reply["kinetic_sweep"]

    ordinary = inspect(page_ids=["hypothesis"])
    assert ordinary["excluded_pages"] == {"hypothesis": "different_grid_or_reference"}
    compared = inspect(barrier_variant=dict(task_id="hypothesis", page_ids=["more"]), include_plot=True)
    assert compared["status"] == "partial" and compared["usable_conditions"] == 2
    pair = compared["barrier_contrast"]
    assert pair["variant_grid_sha256"] != compared["grid_sha256"]
    assert pair["direction"] == "variant_minus_baseline"
    assert pair["barriers_ev"]["tsC"] == pytest.approx(dict(baseline=0.65, variant=0.69, delta=0.04))
    table = compared["table"]
    assert len(table) == 8 and table[0]["reason"] == "no_matching_variant"
    assert table[-1]["reason"] == "no_matching_baseline"
    assert table[4]["value"] is None and table[4]["baseline"]["reason"]
    for i, j in ((2, 1), (3, 0)):
        r = table[i]
        assert r["baseline"]["index"] == i and r["variant"]["index"] == j
        assert r["baseline"]["ph"] == r["variant"]["ph"]
        assert r["baseline"]["value"] == ordinary["table"][i]["value"]
        assert r["value"] == pytest.approx(r["variant"]["value"]-r["baseline"]["value"])
        assert r["value"] < 0
    plot = compared["plot"]["document"]
    assert "variant" in plot["y_axis"]["label"]
    assert len(plot["datasets"]) == 2
    assert all("hypothesis" in d["label"] for d in plot["datasets"])
    selection = dict(axis="potential_v", metric="coverage", species="H*",
                     barrier_variant=dict(task_id="hypothesis", page_ids=["more"]))
    request = dict(scope, since_token=token,
                   snapshot_page=dict(inspect=dict(task_id="base", kinetic_sweep=selection)))
    saved = save("contrast.plot.json", task=request)
    assert saved["status"] == "saved", saved
    assert saved["figure_identity"] == compared["plot"]["figure_identity"]
    assert saved["kinetic_sweep"]["solver_invocations"] == 0
    saved = save("contrast.csv", format="csv", task=request)
    assert saved["kinetic_sweep"]["barrier_contrast"] == pair
    rows = list(csv.DictReader(io.StringIO((tmp_path / "project" / "contrast.csv").read_text())))
    assert rows[0]["value"] == "" and float(rows[2]["value"]) == table[2]["value"]
    assert rows[2]["variant_grid_sha256"] == pair["variant_grid_sha256"]
    assert rows[2]["direction"] == "variant_minus_baseline"
    assert compare_sources(table, ordinary["table"])
    bad = inspect(barrier_variant=dict(task_id="drift"))
    assert bad["status"] == "unavailable" and bad["usable_conditions"] == 0
    assert bad["barrier_contrast"]["reason"] == "different_model_or_reference"
    assert all(row["value"] is None for row in bad["table"])


def compare_sources(table, original):
    return all(t["baseline"] == r for t, r in zip(table[:6], original, strict=True))


def test_distinct_reservoir_ids_cannot_turn_duplicate_controls_into_pairs():
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, recorded_sweep

    def record(task_id, values, barrier):
        steps = [dict(ts="ts", forward_barrier_ev=barrier)]
        item = dict(task_id=task_id, handoff=dict(steps=steps, condition_sweep={}))
        rows = [
            dict(index=i, status="evaluated", temperature_k=300, potential_scale=None, potential_v=None, ph=None,
                 reservoir=dict(id=f"{task_id}-{i}", activities={"gas": x, "buffer": y}),
                 prediction=dict(steady_window="not_checked", coverage={"*": barrier}))
            for i, (x, y) in enumerate(values)
        ]
        sweep = dict(type="open_condition_sweep", conditions=rows, total_conditions=len(rows),
                     normalization="per_reference_site", offset=0, attempted_conditions=len(rows),
                     grid_sha256=task_id*64, condition_context=dict(time_s=1))
        return dict(item=item, parents={}, result=dict(status="ok", required_followups=[sweep]))

    records = dict(a=record("a", [(0.1, 2), (0.3, 2), (0.5, 2)], 0.7),
                   b=record("b", [(0.1, 2), (0.1, 2), (0.3, 3), (0.5, 2)], 0.8))
    opts = RecordedSweep(metric="coverage", species="*", axis="activity", activity_species="gas",
                         barrier_variant=dict(task_id="b"), include_table=True)
    output = recorded_sweep(opts, "a", set(records), records)
    assert output["usable_conditions"] == 1
    assert output["barrier_contrast"]["unpaired_reasons"] == {
        "repeated_condition": 3, "no_matching_variant": 1, "no_matching_baseline": 1,
    }
    assert output["table"][2]["value"] == pytest.approx(0.1)
    assert output["barrier_contrast"]["largest_absolute_change"]["variant_index"] == 3


def test_new_hypothesis_reuses_a_recorded_network_with_its_own_gate(project_session, tmp_path):
    invoke, save = project_session
    scope = dict(task_family="bridge_batch", project_id="test", batch_ref="one-edit",
                 source_ref="synthetic", changes_only=True)
    base = page("base", 1, 3)
    base["handoff"]["time_s"] = 0.002
    base["handoff"].pop("sample_times_s", None)
    stored = invoke(dict(scope, items=[base], detail_ids=["base"]))
    baseline, = stored["details"]["base"]["required_followups"]
    link = dict(task_id="base", grid_sha256=baseline["grid_sha256"],
                forward_barriers_ev={"tsC": 0.68}, hypothesis_ref="synthetic shift")
    change = dict(task_id="trial", task_family="microkinetics", depends_on=["base"], gate_status="PASS",
                  handoff={"model": "open"}, barrier_from_task=link)
    initial = dict(scope, since_token=stored["snapshot_token"])
    reject = invoke(dict(initial, changes=[dict(change, task_id="base")]))
    assert "requires_new_task_id" in str(reject.get("caveats"))
    response = invoke(dict(initial, changes=[change], detail_ids=["base", "trial"]))
    assert response["status"] == "ok", response.get("caveats")
    assert response["solver_invocations"] == response["reused"] == 1
    assert response["details"]["base"] == stored["details"]["base"]
    result, = response["details"]["trial"]["required_followups"]
    assert result["offset"] == 1 and result["attempted_conditions"] == 3
    assert result["barrier_hypothesis"]["hypothesis_ref"] == "synthetic shift"
    prior = dict(scope, since_token=response["snapshot_token"])
    select = dict(axis="potential_v", metric="coverage", species="H*")

    def read(key, **opts):
        return dict(prior, snapshot_page=dict(inspect=dict(task_id=key, kinetic_sweep=select | opts)))

    alone = invoke(read("trial", include_plot=True))["kinetic_sweep"]
    assert all("hypothesis" in d["label"] for d in alone["plot"]["document"]["datasets"])
    paired = invoke(read("base", include_table=True, barrier_variant={"task_id": "trial"}))["kinetic_sweep"]
    assert paired["usable_conditions"] == 3
    assert paired["barrier_contrast"]["hypothesis_ref"] == "synthetic shift"
    assert all(r["value"] < 0 for r in paired["table"])
    table = save("trial.csv", task=read("trial"), format="csv")
    assert table["kinetic_sweep"]["barrier_hypothesis"] == result["barrier_hypothesis"]
    assert "synthetic shift" in (tmp_path / "project" / "trial.csv").read_text()
    back = invoke(read("trial", include_table=True, barrier_variant={"task_id": "base"}))
    assert back["status"] == "ok", back.get("caveats")
    reverse = back["kinetic_sweep"]
    assert reverse["barrier_contrast"]["barriers_ev"]["tsC"]["delta"] == pytest.approx(-0.03)
    assert [r["value"] for r in reverse["table"]] == [-r["value"] for r in paired["table"]]
    sibling = dict(change, task_id="lower", barrier_from_task=dict(
        link, forward_barriers_ev={"tsC": 0.64}, hypothesis_ref="alternate assumption"))
    second = invoke(dict(prior, changes=[sibling]))
    request = read("trial", include_table=True, barrier_variant={"task_id": "lower"})
    both = invoke(dict(request, since_token=second["snapshot_token"]))["kinetic_sweep"]
    assert both["barrier_contrast"]["barriers_ev"]["tsC"]["delta"] == pytest.approx(-0.04)
    assert both["barrier_contrast"]["hypothesis_ref"] == "alternate assumption"
    assert both["condition_context"]["barrier_hypothesis"]["hypothesis_ref"] == "synthetic shift"
    assert all(row["value"] > 0 for row in both["table"])
    for bad, reason in [
        (dict(gate_status="BLOCK"), "passing_source_task_required"),
        (dict(barrier_from_task=dict(link, grid_sha256="0"*64)), "matching_recorded_grid"),
        (dict(barrier_from_task=dict(link, forward_barriers_ev={"unknown": 0.1})), "unknown_hypothesis"),
    ]:
        rejection = invoke(dict(initial, changes=[change | bad], detail_ids=["trial"]))
        assert reason in str(rejection["details"]["trial"]["caveats"])
        assert rejection["solver_invocations"] == 0


def test_control_from_unreviewed_saved_temperature_activity_scan(project_session, tmp_path):
    from test_mcp_skill_discovery import guide

    invoke, save = project_session
    hit, = guide("--examples", "速率控制度", "--limit", "1")
    scope = guide("--example", hit["id"])["template"]["task"]
    base, = scope.pop("items")
    review = base["handoff"].pop("steady_review")
    # A failed or deliberately omitted rate review is not an implicit zero.
    stored = invoke(dict(scope, items=[base], detail_ids=["branch"]))
    original, = stored["details"]["branch"]["required_followups"]
    query = dict(axis="temperature_k", metric="degree_of_rate_control", species="B",
                 transition_state="outC", include_table=True)

    def read(result, key, **options):
        return dict(scope, since_token=result["snapshot_token"],
                    snapshot_page=dict(inspect=dict(task_id=key, kinetic_sweep=query | options)))

    missing = invoke(read(stored, "branch"))["kinetic_sweep"]
    assert missing["omitted_reasons"] == {"steady_review_not_recorded": 4}
    hit, = guide("--examples", "复用已保存的扫描网络补算势垒局部敏感性", "--limit", "1")
    assert hit["template_kind"] == "fragment"
    child, = guide("--example", hit["id"])["template"]["task"]["changes"]
    assert child["handoff"]["steady_review"] == review
    child["gate_status"] = "PASS"
    link = child["barrier_from_task"]
    link["grid_sha256"] = original["grid_sha256"]
    prior = dict(scope, since_token=stored["snapshot_token"])
    solved = invoke(dict(prior, changes=[child], detail_ids=["control", "branch"]))
    assert solved["status"] == "ok", solved["details"]["control"]["caveats"]
    assert solved["solver_invocations"] == solved["reused"] == 1
    assert solved["details"]["branch"] == stored["details"]["branch"]
    controls, = solved["details"]["control"]["required_followups"]
    assert controls["control_source"]["baseline_grid_sha256"] == link["grid_sha256"]
    assert "barrier_hypothesis" not in controls
    response = invoke(read(solved, "control"))
    assert response["solver_invocations"] == response["snapshot_io"]["written_bytes"] == 0
    report = response["kinetic_sweep"]
    assert report["omitted_reasons"] == {"net_flux_below_resolution": 2}
    assert [row["value"] for row in report["table"][::2]] == pytest.approx([-.25, -.25], abs=1e-7)
    assert [row["value"] for row in report["table"][1::2]] == [None, None]
    assert report["condition_context"]["control_source"] == controls["control_source"]
    assert len(report["table"]) == 4
    save("control.csv", task=read(solved, "control"), format="csv")
    with (tmp_path / "project" / "control.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert json.loads(rows[0]["control_source"]) == controls["control_source"]
    assert rows[1]["value"] == "" and rows[1]["reason"] == "net_flux_below_resolution"
    assert abs(float(rows[1]["baseline_net_per_site_s"])) <= float(rows[1]["baseline_resolution_per_site_s"])
    assert rows[1]["lowered_net_per_site_s"] == rows[1]["raised_net_per_site_s"] == ""
    for row in rows[::2]:
        audit = json.loads(row["control_probe"])
        assert audit["products"] == ["B", "C"]
        assert audit["forward_barrier_ev"] == audit["reverse_barrier_ev"] == .76
        h = float(row["step_ev"])
        assert float(row["baseline_net_per_site_s"]) == audit["baseline_net_per_site_s"]["B"]
        for side, direction in (("lowered", -1), ("raised", 1)):
            sample = audit[side]
            assert sample["status"] == "consistent_sampled_endpoints"
            for field in ("forward_barrier_ev", "reverse_barrier_ev"):
                assert sample[field] == pytest.approx(audit[field] + direction * h)
            assert sample["net_per_site_s"]["B"] == float(row[f"{side}_net_per_site_s"])
        kt = Boltzmann * float(row["temperature_k"]) / electron_volt
        restored = kt * math.log(float(row["lowered_net_per_site_s"]) / float(row["raised_net_per_site_s"])) / (2*h)
        assert restored == pytest.approx(float(row["value"]), abs=1e-10)
    for patch, reason in [
        (dict(barrier_from_task=dict(link, grid_sha256="0"*64)), "matching_recorded_grid"),
        (dict(gate_status="BLOCK"), "passing_source_task_required"),
        (dict(handoff=dict(child["handoff"], time_s=1)), "matching_recorded_grid"),
    ]:
        bad = invoke(dict(prior, changes=[child | patch], detail_ids=["control"]))
        assert reason in str(bad["details"]["control"]["caveats"])
        assert bad["solver_invocations"] == 0


def test_reversed_target_flux_does_not_become_zero_control():
    from chem_compute_campaign.open_kinetics import open_transient
    from test_mcp_skill_discovery import guide

    hit, = guide("--examples", "速率控制度", "--limit", "1")
    network = guide("--example", hit["id"])["template"]["task"]["items"][0]["handoff"]
    network.pop("condition_sweep")
    # For equal barriers the net B rate has sign 1 - 2 a_B. Raising
    # the incoming TS makes the sign exp(-h/kT) (1 - a_B) - a_B.
    network["species"]["B"]["activity"] = .49995
    out = open_transient(network)
    review = out["steady_review"]
    assert "degree_of_rate_control" not in review
    assert review["control_unavailable"] == "nonpositive_product_rate_or_unresolved_perturbation"
    assert review["perturbation_failure"]["ts"] == "in"
    assert review["perturbation_failure"]["shift_ev"] == 1e-5
    audit = review["control_probe"]
    assert audit["baseline_net_per_site_s"]["B"] > 0
    pair = audit["channels"]["in"]
    assert pair["lowered"]["net_per_site_s"]["B"] > 0 > pair["raised"]["net_per_site_s"]["B"]


def test_control_reports_rejoin_pages_only_on_common_input_grid(project_session, tmp_path):
    from copy import deepcopy

    from test_mcp_skill_discovery import guide

    invoke, save = project_session
    hit, = guide("--examples", "速率控制度", "--limit", "1")
    task = guide("--example", hit["id"])["template"]["task"]
    source, = task.pop("items")
    review = source["handoff"].pop("steady_review")
    inputs = []
    for label, offset in [("first", 0), ("last", 2)]:
        item = deepcopy(source)
        item["task_id"] = label
        item["handoff"]["page"] = dict(offset=offset, limit=2)
        inputs.append(item)
    inputs.append(dict(inputs[-1], task_id="other", system_ref="different-surface"))
    original = invoke(dict(task, items=inputs, detail_ids=["first", "last"]))
    first, = original["details"]["first"]["required_followups"]
    changes = []
    for label in ("first", "last"):
        changes.append(dict(task_id="control-" + label, task_family="microkinetics",
                            gate_status="PASS", depends_on=[label],
                            barrier_from_task=dict(task_id=label, grid_sha256=first["grid_sha256"]),
                            handoff=dict(model="open", steady_review=review)))
    alternative = deepcopy(changes[-1])
    alternative["task_id"] = "changed-step"
    alternative["handoff"]["steady_review"]["step_ev"] *= 2
    changes.append(alternative)
    changes.append(dict(changes[1], task_id="other-control", system_ref="different-surface", depends_on=["other"],
                        barrier_from_task=dict(task_id="other", grid_sha256=first["grid_sha256"])))
    solved = invoke(dict(task, since_token=original["snapshot_token"], changes=changes))
    assert not solved["failed"]
    opts = dict(axis="temperature_k", metric="degree_of_rate_control", species="B",
                transition_state="in", include_table=True, page_ids=["control-last"])
    inspect = dict(task_id="control-first", kinetic_sweep=opts)
    read = dict(task, since_token=solved["snapshot_token"], snapshot_page=dict(inspect=inspect))
    reply = invoke(read)
    assert reply["solver_invocations"] == 0
    report = reply["kinetic_sweep"]
    assert not report["excluded_pages"], report["excluded_pages"]
    assert [r["index"] for r in report["table"]] == list(range(4))
    assert [r["value"] for r in report["table"][::2]] == pytest.approx([.5, .5], abs=1e-7)
    opts["page_ids"] = ["changed-step", "other-control"]
    partial = invoke(read)["kinetic_sweep"]
    assert partial["excluded_pages"] == {
        "changed-step": "different_grid_or_reference", "other-control": "different_grid_or_reference",
    }
    assert [r["index"] for r in partial["table"]] == [0, 1]
    opts["page_ids"] = ["control-last"]
    save("joined.csv", task=read, format="csv")
    with (tmp_path / "project" / "joined.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [json.loads(r["control_source"])["baseline_task_id"] for r in rows] == ["first"]*2 + ["last"]*2


def test_local_order_from_saved_signed_fluxes(project_session, tmp_path):
    from test_mcp_skill_discovery import guide

    invoke, save = project_session
    hit, = guide("--examples", "速率控制度", "--limit", "1")
    task = guide("--example", hit["id"])["template"]["task"]
    handoff = task["items"][0]["handoff"]
    handoff.pop("steady_review")
    handoff["sample_times_s"] = [15, 20]
    controls = [(.99, 0), (1., 0), (1.03, 0), (1.03, .02), (0., 0)]
    handoff["condition_sweep"]["reservoir_cases"] = [
        dict(id=f"r{i}", evidence="fixture", activities=dict(A=a, B=b)) for i, (a, b) in enumerate(controls)
    ]
    stored = invoke(task)
    assert stored["status"] == "ok"
    hit, = guide("--examples", "局部表观反应级数", "--limit", "1")
    assert hit["template_kind"] == "fragment"
    opts = guide("--example", hit["id"])["template"]["task"]["snapshot_page"]["inspect"]["kinetic_sweep"]
    read = dict({k: v for k, v in task.items() if k != "items"}, since_token=stored["snapshot_token"],
                snapshot_page=dict(inspect=dict(task_id="branch", kinetic_sweep=opts)))

    def inspect(indices):
        opts["local_order_indices"] = indices
        reply = invoke(read)
        assert reply["solver_invocations"] == 0
        return reply["kinetic_sweep"]["local_order"]

    for i in [0, 5]:
        result = inspect([i, i+1, i+2])
        # Equal k gives theta = a/(3+a), rate B = k*theta.
        assert result["value"] == pytest.approx(.75, abs=1e-5)
        assert result["left_slope"] > result["value"] > result["right_slope"]
        assert [r["index"] for r in result["points"]] == [i, i+1, i+2]
        assert result["points"][1]["temperature_k"] == (300 if i == 0 else 310)
    save("orders.csv", task=read, format="csv")
    with (tmp_path / "project" / "orders.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["local_order_point"] for r in rows[5:8]] == ["low", "center", "high"]
    assert sum(bool(row["local_order"]) for row in rows) == 1
    assert float(rows[6]["local_order"]) == pytest.approx(.75, abs=1e-5)
    assert inspect([0, 1, 7])["reason"] == "other_conditions_differ"
    assert inspect([0, 1, 3])["reason"] == "other_conditions_differ"
    assert inspect([4, 1, 2])["reason"] == "positive_increasing_activities_required"
    assert inspect([0, 1, 20])["reason"] == "condition_not_recorded"
    opts["species"] = "A"
    negative = inspect([0, 1, 2])
    assert negative["reason"] == "net_production_not_resolved_positive"
    assert negative["points"][1]["value"] < 0
    assert "value" not in negative


def test_local_order_does_not_convert_missing_stationarity_or_resolution_to_zero():
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, _local_response

    opts = RecordedSweep(axis="activity", activity_species="A", metric="reservoir_production_per_site_s",
                         species="B", local_order_indices=[0, 1, 2])
    rows = {
        i: dict(activity=a, temperature_k=300, reservoir=dict(activities=dict(A=a)),
                flux_resolution_per_site_s=1e-8, status="evaluated",
                prediction=dict(steady_window="within_tolerance", reservoir_production_per_site_s={"B": a**-2}))
        for i, a in enumerate((.9, 1., 1.2))
    }
    assert _local_response(opts, rows)["value"] == pytest.approx(-2)
    rows[1]["prediction"]["steady_window"] = "not_evaluated"
    assert _local_response(opts, rows)["reason"] == "stationary_samples_not_supported"
    rows[1]["prediction"]["steady_window"] = "within_tolerance"
    for resolution in (None, 1.):
        rows[1]["flux_resolution_per_site_s"] = resolution
        result = _local_response(opts, rows)
        assert "value" not in result
        assert result["reason"] == "net_production_not_resolved_positive"


def test_local_apparent_activation_from_signed_saved_rates(monkeypatch, tmp_path):
    from _mcp_router_helpers import load_mcp_module
    from _mcp_test_helpers import skill_example
    from chem_compute_campaign.kinetic_sweep_artifact import sweep_artifact, sweep_csv

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    tool = "chem_compute_campaign_plan_followups"
    run = getattr(load_mcp_module("mcp_campaign_tools"), tool)
    task = skill_example("chem-reaction-kinetics", tool, case="branch-rate-control",
                         reference="product-control.md")["task"]
    item, = task.pop("items")
    handoff = item["handoff"]
    review = handoff.pop("steady_review")
    handoff["sample_times_s"] = [15, 20]
    temperatures = handoff["condition_sweep"]["temperatures"]
    temperatures.append(dict(temperatures[0], temperature_k=330, evidence="synthetic-330"))
    # B has zero activity in the driven series. Changing its energy changes
    # the reverse barrier but cannot change that series' net rate.
    temperatures[1]["species_g_ev"]["B"] = .015
    stored = run(dict(task=dict(task, items=[item])))
    assert stored["status"] == "ok"
    opts = dict(axis="temperature_k", metric="reservoir_production_per_site_s", species="B",
                local_activation_indices=[0, 2, 4])
    read = dict(task, since_token=stored["snapshot_token"],
                snapshot_page=dict(inspect=dict(task_id="branch", kinetic_sweep=opts)))
    reply = run(dict(task=read))
    assert reply.get("solver_invocations") == 0, reply.get("caveats")
    result = reply["kinetic_sweep"]["local_activation_ev"]
    # Equal rates give r_B = k/4 with k proportional to T exp(-0.76 eV / kBT).
    # Differentiate the interpolant through three known log rates against 1/T.
    q0, q1, q2 = (1 / t for t in (300, 310, 330))
    logs = [math.log(t) - .76 * electron_volt / (Boltzmann * t) for t in (300, 310, 330)]
    weights = [(q1-q2)/((q0-q1)*(q0-q2)), 1/(q1-q0)+1/(q1-q2), (q1-q0)/((q2-q0)*(q2-q1))]
    expected = -Boltzmann / electron_volt * sum(w*y for w, y in zip(weights, logs, strict=True))
    assert result["value"] == pytest.approx(expected, abs=1e-8)
    assert result["left_ev"] < expected < result["right_ev"]
    assert result["points"][2]["temperature_evidence"] == "synthetic-330"
    report, receipt = sweep_artifact(read, tmp_path, table=True)
    assert receipt["local_activation_ev"]["indices"] == [0, 2, 4]
    rows = list(csv.DictReader(io.StringIO(sweep_csv(report, stored["snapshot_token"]))))
    assert sum(bool(row["local_activation_ev"]) for row in rows) == 1
    assert float(rows[2]["local_activation_ev"]) == pytest.approx(expected)
    opts["transition_state"] = "outB"
    reread = run(dict(task=read))
    assert reread["solver_invocations"] == 0
    with_barrier = reread["kinetic_sweep"]["local_activation_ev"]
    assert with_barrier["value"] == result["value"] and with_barrier["reference_ts"] == "outB"
    assert [p["reference_barrier"]["reverse_ev"] for p in with_barrier["points"]] == pytest.approx([.76, .745, .76])
    report, receipt = sweep_artifact(read, tmp_path, table=True)
    assert receipt["local_activation_ev"]["reference_ts"] == "outB"
    rows = list(csv.DictReader(io.StringIO(sweep_csv(report, stored["snapshot_token"]))))
    assert float(rows[2]["reference_forward_ev"]) == .76 and float(rows[2]["reference_reverse_ev"]) == pytest.approx(.745)
    assert not rows[3]["reference_forward_ev"] and not rows[3]["local_activation_ev"]
    child = dict(task_id="control", task_family="microkinetics", gate_status="PASS", depends_on=["branch"],
                 barrier_from_task=dict(task_id="branch", grid_sha256=report["grid_sha256"]),
                 handoff=dict(model="open", steady_review=review))
    control = run(dict(task=dict(task, since_token=stored["snapshot_token"], changes=[child])))
    control_read = dict(task, since_token=control["snapshot_token"],
                        snapshot_page=dict(inspect=dict(task_id="control", kinetic_sweep=opts)))
    child_report, receipt = sweep_artifact(control_read, tmp_path, table=True)
    assert receipt["solver_invocations"] == 0
    assert receipt["local_activation_ev"]["reference_task_id"] == "branch"
    center = child_report["local_activation_ev"]["points"][1]
    assert center["reference_barrier"] == with_barrier["points"][1]["reference_barrier"]
    opts["transition_state"] = "unknown"
    missing = run(dict(task=read))["kinetic_sweep"]["local_activation_ev"]
    assert missing["value"] == result["value"]
    assert missing["points"][1]["reference_barrier"] == {"reason": "transition_state_not_recorded_at_temperature"}
    del opts["transition_state"]
    for indices, reason in [([0, 2, 5], "other_conditions_differ"), ([1, 3, 5], "net_production_not_resolved_positive"),
                            ([0, 4, 2], "positive_increasing_temperatures_required")]:
        opts["local_activation_indices"] = indices
        invalid = run(dict(task=read))["kinetic_sweep"]["local_activation_ev"]
        assert "value" not in invalid and invalid["reason"] == reason


def test_fixed_temperature_and_fixed_rhe_probe_different_series_on_one_grid():
    from chem_compute_campaign.kinetic_sweep_artifact import sweep_csv
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, recorded_sweep

    rows = []
    metric = "reservoir_production_per_site_s"
    for temperature in (300, 310, 330):
        for i, a in enumerate((.9, 1., 1.2)):
            # Analytic fixture: inverse order, negative apparent activation.
            rate = math.exp(.09 * electron_volt / (temperature * Boltzmann)) / a
            rows.append(dict(
                index=len(rows), temperature_k=temperature, temperature_evidence="synthetic",
                potential_scale="RHE", potential_v=-.1, ph=7., status="evaluated",
                reservoir=dict(id=f"r{i}", activities={"A": a}),
                prediction=dict(steady_window="within_tolerance", flux_resolution_per_site_s={"B": 1e-8},
                                reservoir_production_per_site_s={"B": rate}),
            ))
    grid = dict(type="open_condition_sweep", offset=0, attempted_conditions=9, total_conditions=9,
                grid_sha256="a"*64, normalization="per_reference_site", conditions=rows,
                condition_context=dict(potential_scale="RHE", time_s=20))
    page = dict(item=dict(handoff={}), result=dict(status="ok", required_followups=[grid]), parents={})

    def inspect(axis="temperature_k", **opts):
        selected = RecordedSweep(axis=axis, metric=metric, species="B", include_table=True, **opts)
        return recorded_sweep(selected, "scan", selected.select("scan", ["scan"]), {"scan": page})

    thermal = dict(local_activation_indices=[1, 4, 7])
    assert inspect(**thermal)["local_activation_ev"]["value"] == pytest.approx(-.09)
    converted = inspect(potential_scale="SHE", **thermal)["local_activation_ev"]
    assert converted["reason"] == "other_conditions_differ"
    assert {point["native_potential_v"] for point in converted["points"]} == {-.1}
    assert len({point["potential_v"] for point in converted["points"]}) == 3
    isolated = inspect(axis="activity", potential_scale="SHE", activity_species="A",
                       local_order_indices=[3, 4, 5])
    table = list(csv.DictReader(io.StringIO(sweep_csv(isolated, "synthetic"))))
    assert float(table[4]["local_order"]) == pytest.approx(-1)
    assert [r["index"] for r in table if r["local_order"]] == ["4"]
    rows[4].pop("temperature_evidence")
    assert inspect(**thermal)["local_activation_ev"]["reason"] == "temperature_evidence_unavailable"


@pytest.mark.parametrize("native,display,ph,sign", [("RHE", "SHE", 2., 1), ("SHE", "RHE", 5., -1)])
def test_local_activation_round_trip_requires_exact_native_voltages(native, display, ph, sign):
    from chem_compute_campaign.kinetic_sweep_artifact import sweep_csv
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, recorded_sweep
    from chem_compute_core.electrochemistry import nernst_ev_per_ph

    metric = "reservoir_production_per_site_s"
    rows = []
    for i, t in enumerate([298., 350., 425.]):
        voltage = .1 + sign * nernst_ev_per_ph(t) * ph
        rows.append(dict(
            index=i, temperature_k=t, temperature_evidence="fixture", potential_scale=native,
            potential_v=voltage, ph=ph, status="evaluated", prediction={
                "steady_window": "within_tolerance", "flux_resolution_per_site_s": {"B": 1e-9},
                metric: {"B": math.exp(-.1 * electron_volt / (t * Boltzmann))},
            },
        ))
    page = dict(type="open_condition_sweep", offset=0, attempted_conditions=3, total_conditions=3,
                grid_sha256="a"*64, normalization="per_reference_site", conditions=rows,
                condition_context=dict(potential_scale=native, time_s=20))
    record = dict(result=dict(status="ok", required_followups=[page]), parents={})

    def read(scale):
        options = RecordedSweep(axis="temperature_k", species="B", metric=metric, potential_scale=scale,
                                local_activation_indices=[0, 1, 2], include_table=True)
        return recorded_sweep(options, "scan", {"scan"}, {"scan": record})

    assert read(native)["local_activation_ev"]["reason"] == "other_conditions_differ"
    report = read(display)
    response = report["local_activation_ev"]
    assert len({p["potential_v"] for p in response["points"]}) > 1
    assert response["value"] == pytest.approx(.1)
    exported = list(csv.DictReader(io.StringIO(sweep_csv(report, "test"))))
    for row, raw in zip(exported, rows, strict=True):
        shift = sign * nernst_ev_per_ph(raw["temperature_k"]) * ph
        assert float(row["round_trip_potential_v"]) + shift == float(row["native_potential_v"]) == raw["potential_v"]
    rows[1]["potential_v"] = math.nextafter(rows[1]["potential_v"], math.inf)
    assert read(display)["local_activation_ev"]["reason"] == "other_conditions_differ"
