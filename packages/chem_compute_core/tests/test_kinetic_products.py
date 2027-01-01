"""Observed product splits are not gross turnover or measured Faradaic efficiencies."""

import csv
import math
from copy import deepcopy
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_che_candidate_replay import analytical, components, item, network
from test_kinetic_conditions import redox
from test_mcp_skill_discovery import guide

TOOL = "chem_compute_campaign_plan_followups"


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("product-splits")
    project = root / "project"
    project.mkdir()
    return project


@pytest.fixture(scope="module")
def service(project):
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(project.parent / "evidence"))
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        assert call_mcp_tool(server, "chem_compute_list_servers", {}, 2)["status"] == "ok"
        listing = call_mcp_tool(server, "chem_compute_list_tools", dict(server="compute", tool=TOOL, detail="full"), 3)
        assert listing["tools"][0]["inputSchema"]["required"] == ["task"]
        numbers = count(4)

        def call(task, tool=TOOL):
            args = dict(task=task) if tool == TOOL else task
            return call_mcp_tool(server, tool, args, next(numbers))

        yield call


def test_reversible_release_is_not_net_production(service):
    data = redox(voltage=0)
    data.update(condition_sweep=dict(potentials_v=[0]))
    task = dict(task_family="microkinetics", task_id="equilibrium", gate_status="PASS", handoff=data)
    data["page"] = dict(limit=1, detail="full")
    full = service(task)["required_followups"][0]["conditions"][0]["prediction"]
    rate, = full["rates"]
    data["page"] = dict(limit=1)
    brief = service(task)["required_followups"][0]["conditions"][0]["prediction"]
    assert abs(brief["reservoir_production_per_site_s"]["H+"]) < 1e-10
    assert rate["reverse_flux_per_site_s"] > 1
    assert brief["flux_resolution_per_site_s"] == full["flux_resolution_per_site_s"]
    assert brief["reservoir_formation_per_site_s"] == full["reservoir_formation_per_site_s"]
    assert brief["reservoir_formation_per_site_s"]["H+"] == pytest.approx(rate["reverse_flux_per_site_s"])
    data["page"]["plot"] = dict(axis="potential_v", metric="reservoir_formation_per_site_s", species="H+")
    plot = service(task)["required_followups"][0]["plot"]["document"]
    assert "Gross" in plot["y_axis"]["label"]
    assert plot["datasets"][0]["points"][0]["y"] == pytest.approx(rate["reverse_flux_per_site_s"])


def test_analytical_competing_sinks_match_paged_branch_comparison(service, project):
    receipt = service(components(), "chem_compute_project_free_energy")
    model = network(receipt)
    model["steady_review"].pop("product")
    model["steady_review"].pop("step_ev")
    model["condition_sweep"]["potentials_v"] = [-0.08, 0.0, 0.08, 0.4]
    del model["periodic_state"]["free_energy"]
    scope = dict(task_family="bridge_batch", project_id="kinetics", batch_ref="sinks",
                 source_ref="synthetic", changes_only=True)
    jobs = [item("signed", receipt)]
    for index in [4, 0]:
        net = deepcopy(model)
        net["page"] = dict(offset=index, limit=4)
        child = item(f"voltage-{index}", net, "microkinetics", ["signed"])
        child["reference_from_task_id"] = "signed"
        jobs.append(child)
    result = service(dict(scope, items=jobs))
    assert result["status"] == "ok" and not result["failed"], result.get("rows")
    hit, = guide("--examples", "电位扫描后比较产物选择性", "--limit", "1")
    assert hit["template_kind"] == "recorded" and hit["tool"] == TOOL
    assert guide("--examples", "哪种产物占优", "--limit", "1") == [hit]
    assert guide("--examples", "净产率与生成通量", "--limit", "1") == [hit]
    template = guide("--example", hit["id"])["template"]["task"]
    template["since_token"] = result["snapshot_token"]
    request = template["snapshot_page"]["inspect"]
    selection = request.pop("kinetic_sweep")
    observed = service(template)
    assert observed["solver_invocations"] == observed["snapshot_io"]["written_bytes"] == 0
    options = observed["kinetic_sweep_options"]["metrics"][selection["metric"]]
    assert options["basis"] == "molar_net_production_of_listed_products"
    assert options["species"] == ["H2", "C2H6"] and options["species_count"] == 2
    request["kinetic_sweep"] = selection
    params = {k: v for k, v in selection.items() if not k.startswith("include_")}

    def read(**options):
        inspect = dict(task_id="voltage-0", kinetic_sweep=params | options)
        reply = service(dict(scope, since_token=result["snapshot_token"], snapshot_page=dict(inspect=inspect)))
        assert reply["status"] == "ok", reply.get("caveats")
        assert not reply["solver_invocations"]
        return reply["kinetic_sweep"]

    compact = read()
    assert "table" not in compact and compact["status"] == "partial"
    assert compact["products"] == ["H2", "C2H6"]
    assert compact["failed_indices"] == [6, 7]
    assert compact["series"][0]["leading_product_counts"] == {"H2": 2, "C2H6": 1}
    detailed = read(include_plot=True, include_table=True)
    assert detailed == service(template)["kinetic_sweep"]
    args = dict(operation="from_kinetic_sweep", project_root=str(project), path="split.csv",
                task=template, format="csv")
    spec = dict(server="visualization", tool="visualization_scientific_plot", arguments=args)
    saved = service(spec, "chem_compute_call_tool")["result"]
    assert saved["kinetic_sweep"]["solver_invocations"] == 0
    with (project / "split.csv").open() as stream:
        exported = list(csv.DictReader(stream))
    assert [r["leader"] for r in exported[::2]] == ["H2", "C2H6", "H2", ""]
    assert exported[-1]["value"] == "" and exported[-1]["reason"]
    assert detailed["value_unit"] == "fraction"
    assert detailed["basis"] == "molar_net_production_of_listed_products"
    assert detailed["plot"]["omitted_indices"] == [6, 7]
    doc = detailed["plot"]["document"]
    assert "molar" in doc["y_axis"]["label"].lower()
    assert len(doc["datasets"]) == 2
    for row in detailed["table"][:6]:
        _, h2, ethane = analytical(receipt["rows"][0]["delta_g_ev"], row["potential_v"], row["ph"])
        split = row["split"]
        assert row["value"] == pytest.approx(h2 / (h2 + ethane), abs=1e-9)
        assert split["net_per_site_s"] == pytest.approx({"H2": h2, "C2H6": ethane}, rel=1e-7)
        assert split["leader"] == ("H2" if h2 > ethane else "C2H6")
        assert split["steady_review"] == "consistent_sampled_endpoints"
        assert split["sampled_endpoints_support"] is True
        assert sum(split["fractions"].values()) == pytest.approx(1)
        source = doc["datasets"][row["index"] % 2]["source"]["point_sources"][str(row["index"])]
        assert source["split"] == split
    weighted = read(electron_equivalents={"H2": 2, "C2H6": 2}, include_table=True)
    assert weighted["basis"] == "electron_equivalents_of_listed_net_products"
    assert weighted["table"][2]["value"] == detailed["table"][2]["value"]
    negative = read(products=["H2", "C2H4"], include_table=True)
    assert negative["status"] == "unavailable"
    assert negative["table"][0]["reason"] == "negative_net_product"
    assert negative["table"][0]["value"] is None
    split = negative["table"][0]["split"]
    assert split["net_per_site_s"]["C2H4"] < -split["denominator_resolution_per_site_s"]
    assert "C2H4" not in split["individually_unresolved"]
    assert negative["omitted_reasons"]["negative_net_product"] == 6
    assert read() == compact
    comparison = read(compare=dict(from_index=0, to_index=2, barrier_errors="shared_additive_offsets"))["comparison"]
    assert comparison["delta_percentage_points"] == pytest.approx(-25.10520286)
    assert comparison["uncertainty_status"] == "barrier_covariance_not_recorded"
    assert "sigma_fraction" not in comparison


def test_temperature_channels_do_not_mix_and_retain_local_uncertainty(service, project):
    data = redox(voltage=0)
    for key, barrier in (("B", 0.69), ("C", 0.72)):
        data["species"][key] = dict(data["species"]["H+"], formula="H2", charge=0, activity=0.0)
        data["steps"].append(dict(
            data["steps"][0], ts=key, reactants={"H*": 2}, products={key: 1, "*": 2},
            forward_barrier_ev=barrier, connectivity_evidence=f"synthetic channel {key}",
        ))
    data["steady_review"] = dict(
        products=["B", "C"], initials=[{"*": 0, "H*": 1}], coverage_tolerance=1e-7, product="B", step_ev=1e-5,
        barrier_covariance_ev2=[[0, 0, 0], [0, 1e-6, 0], [0, 0, 1e-6]],
    )
    data["condition_sweep"] = dict(
        potentials_v=[0], ph_values=[0, 1],
        temperatures=[
            dict(temperature_k=t, species_g_ev=dict.fromkeys(data["species"], 0.0),
                 forward_barriers_ev=dict(tsC=0.65, B=first, C=second), evidence=f"synthetic at {t}")
            for t, first, second in ((300, 0.69, 0.72), (350, 0.72, 0.69))
        ],
    )
    data["page"] = dict(plot=dict(metric="net_product_selectivity", axis="temperature_k", species="B"))
    schema = service(dict(task_family="microkinetics", schema="condition_sweep"))["schema"]
    assert "net_product_selectivity" in schema["$defs"]["SweepPlot"]["properties"]["metric"]["enum"]
    task = dict(task_id="competing", task_family="microkinetics", handoff=data, gate_status="PASS")
    scope = dict(task_family="bridge_batch", project_id="kinetics", batch_ref="temperatures",
                 source_ref="synthetic", changes_only=True)
    reply = service(dict(scope, items=[task], detail_ids=["competing"]))
    assert reply["status"] == "ok", reply.get("caveats")
    sweep, = reply["details"]["competing"]["required_followups"]
    assert sweep["plot"]["status"] == "ok"
    datasets = sweep["plot"]["document"]["datasets"]
    assert len(datasets) == 2
    for dataset in datasets:
        assert len(dataset["points"]) == 2
        for point in dataset["points"]:
            t = point["x"]
            kt = 8.617333262145e-5 * t
            fraction = 1 / (1 + math.exp((-0.03 if t == 300 else 0.03) / kt))
            assert point["y"] == pytest.approx(fraction)
            split = dataset["source"]["point_sources"][point["point_id"]]["split"]
            assert split["leader"] == ("B" if t == 300 else "C")
            sigma = math.sqrt(2e-6) * fraction * (1 - fraction) / kt
            assert split["selectivity_sigma"]["B"] == pytest.approx(sigma, rel=1e-5)


    def compare(i, j, *, axis="temperature_k", **fields):
        query = dict(data["page"]["plot"], axis=axis, compare=dict(from_index=i, to_index=j, **fields))
        inspection = dict(task_id="competing", kinetic_sweep=query)
        answer = service(dict(scope, since_token=reply["snapshot_token"], snapshot_page=dict(inspect=inspection)))
        assert answer["status"] == "ok", answer.get("caveats")
        assert answer["solver_invocations"] == 0
        return answer["kinetic_sweep"]["comparison"]

    unpaired = compare(0, 2)
    assert "sigma_fraction" not in unpaired and unpaired["uncertainty_status"] == "not_requested"
    paired = compare(0, 2, barrier_errors="shared_additive_offsets")
    points = datasets[0]["points"]
    assert paired["delta_percentage_points"] == pytest.approx(100 * (points[1]["y"] - points[0]["y"]))
    s = [p["y"] * (1 - p["y"]) / (8.617333262145e-5 * p["x"]) for p in points]
    assert paired["sigma_fraction"] == pytest.approx(math.sqrt(2e-6) * abs(s[1] - s[0]), rel=1e-5)
    assert paired["sigma_percentage_points"] == pytest.approx(100 * paired["sigma_fraction"])
    same = compare(0, 1, axis="ph", barrier_errors="shared_additive_offsets")
    assert same["sigma_fraction"] < 1e-10 and abs(same["delta_percentage_points"]) < 1e-10
    assert compare(0, 3)["reason"] == "different_fixed_conditions"
    assert compare(0, 4)["reason"] == "missing_or_unresolved_endpoint"

    def visual(**args):
        spec = dict(server="visualization", tool="visualization_scientific_plot",
                    arguments=dict(project_root=str(project), **args))
        return service(spec, "chem_compute_call_tool")["result"]

    reverse = compare(2, 0, barrier_errors="shared_additive_offsets")
    assert reverse["delta_percentage_points"] == -paired["delta_percentage_points"]
    assert reverse["sigma_percentage_points"] == paired["sigma_percentage_points"]
    for expected in [paired, reverse, compare(0, 3, barrier_errors="shared_additive_offsets")]:
        start, end = expected["from_index"], expected["to_index"]
        query = dict(data["page"]["plot"], compare=dict(
            from_index=start, to_index=end, barrier_errors="shared_additive_offsets"
        ))
        inspect = dict(task_id="competing", kinetic_sweep=query)
        request = dict(scope, since_token=reply["snapshot_token"], snapshot_page=dict(inspect=inspect))
        assert expected["to_condition"]["ph"] == end % 2
        for fmt in ("json", "csv"):
            path = f"contrast-{end}.{fmt}"
            saved = visual(operation="from_kinetic_sweep", task=request, format=fmt, path=path)
            assert saved["status"] == "saved" and saved["kinetic_sweep"]["solver_invocations"] == 0
            assert saved["kinetic_sweep"]["comparison"] == expected
            if fmt == "json":
                opened = visual(operation="load", path=path)
                source = opened["document"]["datasets"][0]["source"]
                assert source["analysis_input_identity"]["comparison"] == expected
            else:
                with (project / path).open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                assert rows[start]["comparison_endpoint"] == "from" and not rows[start]["delta_percentage_points"]
                assert rows[end]["comparison_endpoint"] == "to"
                if end != 3:
                    assert float(rows[end]["delta_percentage_points"]) == expected["delta_percentage_points"]
                    assert float(rows[end]["sigma_percentage_points"]) == expected["sigma_percentage_points"]
                else:
                    assert rows[end]["comparison_reason"] == "different_fixed_conditions"
                    assert all(not row["delta_percentage_points"] for row in rows)


def test_weighted_split_is_not_molar_selectivity_or_a_steady_state_claim():
    from chem_compute_campaign.kinetic_sweep import SweepPlot

    pred = dict(
        reservoir_production_per_site_s={"CO": 2.0, "CH4": 1.0},
        reservoir_formation_per_site_s={"CO": 12.0, "CH4": 1.0},
        flux_resolution_per_site_s={"CO": 1e-8, "CH4": 1e-8}, steady_window="unresolved",
    )
    row = dict(prediction=pred)
    opts = dict(metric="net_product_selectivity", axis="potential_v", species="CO", products=["CO", "CH4"])
    molar = SweepPlot(**opts).resolved({})
    assert molar.project(row)["split"]["fractions"]["CO"] == pytest.approx(2/3)
    weighted = SweepPlot(**opts, electron_equivalents={"CO": 2, "CH4": 8}).resolved({})
    split = weighted.project(row)["split"]
    assert split["fractions"]["CO"] == pytest.approx(1/3)
    assert split["leader"] == "CH4" and not split["sampled_endpoints_support"]
    assert split["gross_formation_per_site_s"]["CO"] == 12
    assert split["denominator_per_site_s"] == 12
    with pytest.raises(ValueError, match="electron_equivalents_must_match"):
        SweepPlot(**opts, electron_equivalents={"CO": 2}).resolved({})
    pred["reservoir_production_per_site_s"]["CO"] = 1.0
    assert molar.project(row)["split"]["tied_products"] == ["CO", "CH4"]
    pred["reservoir_production_per_site_s"] = {"CO": 1e-12, "CH4": 1e-12}
    assert molar.project(row)["reason"] == "unresolved_denominator"
    del pred["flux_resolution_per_site_s"]
    assert weighted.project(row)["reason"] == "flux_resolution_not_recorded"


def test_resolution_limited_leaders_preserve_point_estimates_and_weight_the_floors():
    from chem_compute_campaign.kinetic_sweep import SweepPlot

    rates = {"CO": 1.0, "CH4": 1.0001}
    pred = dict(
        reservoir_production_per_site_s=rates,
        flux_resolution_per_site_s={"CO": 0.00005, "CH4": 0.00006}, steady_window="within_tolerance",
    )
    opts = dict(metric="net_product_selectivity", axis="potential_v", species="CO", products=["CO", "CH4"])
    molar = SweepPlot(**opts).resolved({})
    split = molar.project(dict(prediction=pred))["split"]
    assert split["fractions"]["CH4"] > 0.5 and split["leader"] is None
    assert split["lead_status"] == "within_flux_resolution"
    assert split["unresolved_products"] == ["CO", "CH4"]
    rates["CH4"] = 1.0002
    assert molar.project(dict(prediction=pred))["split"]["leader"] == "CH4"
    weighted = SweepPlot(**opts, electron_equivalents={"CO": 2, "CH4": 8}).resolved({})
    rates["CH4"] = 0.25006
    split = weighted.project(dict(prediction=pred))["split"]
    assert split["leader"] is None and split["lead_status"] == "within_flux_resolution"
    del pred["flux_resolution_per_site_s"]
    pred.update(residual_within_tolerance=True, steady_review=dict(
        status="consistent_sampled_endpoints", selectivity={key: v / sum(rates.values()) for key, v in rates.items()},
    ))
    old = molar.project(dict(prediction=pred))["split"]
    assert old["leader"] is None and old["lead_status"] == "flux_resolution_not_recorded"
    assert old["fractions"] == pred["steady_review"]["selectivity"]


def test_discovery_needs_recorded_review_not_just_a_planned_denominator():
    from chem_compute_campaign.kinetic_sweep_report import recorded_options

    products = [f"product-{i}" for i in range(14)]
    record = dict(item=dict(handoff=dict(steady_review=dict(products=products))))
    prediction = dict(reservoir_production_per_site_s=dict.fromkeys(products, 1.0),
                      steady_window="within_tolerance", residual_within_tolerance=True)
    point = dict(status="evaluated", temperature_k=300, prediction=prediction)
    page = dict(condition_context=dict(time_s=1), conditions=[point], offset=0,
                total_conditions=1, attempted_conditions=1)
    metric = "net_product_selectivity"
    assert metric not in recorded_options(page, record)["metrics"]
    prediction["steady_review"] = dict(
        status="consistent_sampled_endpoints", selectivity=dict.fromkeys(products, 1/len(products)),
    )
    preview = recorded_options(page, record)["metrics"][metric]
    assert preview["species"] == products[:12] and preview["species_count"] == 14
    prediction["steady_review"]["selectivity"].pop(products[-1])
    assert metric not in recorded_options(page, record)["metrics"]
