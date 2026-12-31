"""Recover an editable multi-series report from persisted condition pages, not solver inputs."""

import csv
import io
import json
import subprocess
import sys
from hashlib import sha256
from itertools import count
from pathlib import Path

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_kinetic_conditions import redox

TOOL = "chem_compute_campaign_plan_followups"


def page(task_id, start, limit, scale="SHE", detail="summary"):
    data = redox(voltage=0)
    data["che"].update(potential_range_v=[-0.065, 0.05])
    data["che"]["convention"]["potential_scale"] = scale
    data["condition_sweep"] = dict(potentials_v=[-0.06, 0, 0.08], ph_values=[0, 2])
    data["page"] = dict(offset=start, limit=limit, detail=detail)
    return dict(task_id=task_id, task_family="microkinetics", handoff=data, gate_status="PASS")


def test_stdio_snapshot_report_is_page_independent_and_preserves_failed_points(tmp_path):
    scope = dict(task_family="bridge_batch", project_id="test", batch_ref="curve",
                 source_ref="synthetic", changes_only=True)
    project = tmp_path / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    numbers = count(5)
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        servers = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)
        assert "visualization" in servers["servers"]
        binding = servers["skill_binding"]
        entry = Path(binding["root"]) / binding["guide"]
        assert entry == Path(__file__).resolve().parents[3] / ".codex/skills/chem-knowledge/assets/chemexpert-73/guide.py"

        def guide(*args):
            cmd = [sys.executable, "-B", str(entry), *args, "--json"]
            return json.loads(subprocess.check_output(cmd, cwd=tmp_path))

        hit, = guide("--examples", "将扫描覆盖度导出 CSV", "--limit", "1")
        template = guide("--example", hit["id"])["template"]
        assert template["server"] == "visualization" and template["tool"] == "visualization_scientific_plot"
        catalog = call_mcp_tool(server, "chem_compute_list_tools", dict(
            server="visualization", tool="visualization_scientific_plot", detail="full",
        ), 3)
        schema = catalog["tools"][0]["inputSchema"]["properties"]
        assert "from_kinetic_sweep" in schema["operation"]["enum"] and "task" in schema

        def call(**fields):
            return call_mcp_tool(server, TOOL, dict(task=scope | fields), next(numbers))

        complete = [page("whole-b", 3, 3), page("whole-a", 0, 3)]
        for item in complete:
            del item["handoff"]["che"]["potential_range_v"]
        result = call(items=[
            *complete,
            page("part-c", 4, 2), page("part-a", 0, 2), page("part-b", 2, 2),
            page("part-full", 1, 1, detail="full"), page("all", 0, 6), page("rhe", 0, 6, "RHE"),
        ])
        assert result["status"] == "ok", result.get("caveats")
        token = result["snapshot_token"]

        def discover(key):
            result = call(since_token=token, snapshot_page=dict(inspect=dict(task_id=key)))
            assert result["solver_invocations"] == result["snapshot_io"]["written_bytes"] == 0
            assert "input" not in result and "kinetic_sweep" not in result
            return result["kinetic_sweep_options"]

        choices = discover("part-a")
        assert choices["scope"] == "recorded_page" and choices["total_conditions"] == 6
        assert choices["potential_scale"] == "SHE" and choices["evaluated_conditions"] == 2
        assert choices["axes"]["potential_v"]["distinct_values"] == 1
        assert choices["axes"]["ph"]["distinct_values"] == 2
        assert choices["metrics"]["coverage"]["species"] == ["*", "H*"]
        assert choices["metrics"]["coverage"]["unit"] == "1/reference site"
        assert "H+" in choices["metrics"]["reservoir_production_per_site_s"]["species"]
        assert "net_product_selectivity" not in choices["metrics"]
        assert discover("part-full")["metrics"] == choices["metrics"]
        empty = discover("part-c")
        assert empty["status"] == "no_recorded_values" and empty["metrics"] == empty["axes"] == {}

        options = dict(axis="potential_v", species="H*", metric="coverage")

        def inspect(key="part-a", **opts):
            request = dict(task_id=key, kinetic_sweep=options | opts)
            reply = call(since_token=token, snapshot_page=dict(inspect=request))
            assert reply["status"] == "ok", reply.get("caveats")
            assert reply["solver_invocations"] == reply["snapshot_io"]["written_bytes"] == 0
            return reply["kinetic_sweep"]

        example = skill_example("chem-reaction-kinetics", TOOL, case="recorded-sweep")
        example["task"]["since_token"] = token
        small = call_mcp_tool(server, TOOL, example, next(numbers))["kinetic_sweep"]
        assert small == inspect(task_prefix="part-")
        assert "table" not in small and "plot" not in small and small["status"] == "partial"
        assert small["failed_indices"] == [4, 5] and small["duplicate_indices"] == [1]
        assert small["missing_ranges"] == []
        assert [g["count"] for g in small["series"]] == [2, 2]
        assert small["value_unit"] == "1/reference site"
        output = dict(include_table=True, include_plot=True)
        split = inspect(task_prefix="part-", **output)
        single = inspect("all", **output)
        assert single["table"] == split["table"] and single["plot"] == split["plot"]
        assert [row["index"] for row in split["table"]] == list(range(6))
        assert split["table"][4]["value"] is None and split["table"][4]["reason"]
        assert split["plot"]["omitted_indices"] == [4, 5]
        assert split["plot"]["scope"] == "recorded_grid"
        assert split["plot"]["document"]["datasets"][0]["points"][1]["x"] == 0
        hole = inspect(page_ids=["part-c"], **output)
        assert hole["missing_ranges"] == [[2, 3]]
        assert hole["plot"]["status"] == "partial"
        mixed = inspect(page_ids=["rhe"], **output)
        assert mixed["excluded_pages"] == {"rhe": "different_grid_or_reference"}
        assert mixed["missing_ranges"] == [[2, 5]]
        assert len(mixed["table"]) == 2
        rhe = inspect("all", potential_scale="RHE", **output)
        from chem_compute_core.electrochemistry import nernst_ev_per_ph

        displacement = 2 * nernst_ev_per_ph(300)
        for native, shifted in zip(single["table"], rhe["table"], strict=True):
            assert shifted["value"] == native["value"]
            assert shifted["potential_v"] == pytest.approx(native["potential_v"] + (displacement if native["ph"] else 0))
        assert "RHE" in rhe["plot"]["document"]["x_axis"]["label"]
        point = rhe["plot"]["document"]["datasets"][1]["source"]["point_sources"]["3"]
        assert point["native_potential_v"] == 0 and point["native_potential_scale"] == "SHE"
        assert point["potential_reference_scale"] == "SHE"
        she = inspect("rhe", potential_scale="SHE", **output)
        assert she["table"][3]["potential_v"] == pytest.approx(-displacement)
        flux = inspect("all", metric="reservoir_production_per_site_s", species="H+", **output)
        assert flux["value_unit"] == "1/(reference site s)"
        assert flux["table"][0]["value"] == flux["plot"]["document"]["datasets"][0]["points"][0]["y"]
        empty = inspect("all", species="unknown", **output)
        assert empty["status"] == "unavailable" and "document" not in empty["plot"]
        assert inspect("all", **output) == single
        curve = inspect("whole-a", task_prefix="whole-", **output)
        assert curve["status"] == "ok" and curve["usable_conditions"] == 6
        assert all(g["count"] == 3 for g in curve["series"])

        def visualize(operation, path="series.plot.json", **kwargs):
            args = dict(operation=operation, project_root=str(project), path=path, **kwargs)
            spec = dict(server="visualization", tool="visualization_scientific_plot", arguments=args)
            return call_mcp_tool(server, "chem_compute_call_tool", spec, next(numbers))["result"]

        figure = curve["plot"]
        saved = visualize("save", document=figure["document"])
        assert saved["status"] == "saved", saved
        exported = visualize("export", output_stem="series", formats=["svg"])
        assert exported["figure_identity"] == figure["figure_identity"]
        artifact, = exported["artifacts"]
        assert b"<svg" in (project / artifact["path"]).read_bytes()

        source = example["task"]
        operation = "from_kinetic_sweep"
        path = "partial.plot.json"
        missing = dict(source, since_token="0" * 64)
        blocked = visualize(operation, path, task=dict(source, project_id="other"))
        assert blocked["status"] == "blocked" and not (project / path).exists()
        blocked = visualize(operation, path, task=missing)
        assert blocked["status"] == "blocked" and not (project / path).exists()
        blocked = visualize(operation, path, task=dict(source, changes=[]))
        assert blocked["status"] == "blocked" and not (project / path).exists()
        saved = visualize(operation, path, task=source)
        assert saved["status"] == "saved" and "document" not in saved, saved
        assert saved["figure_identity"] == split["plot"]["figure_identity"]
        assert saved["kinetic_sweep"]["status"] == "partial"
        assert saved["kinetic_sweep"]["failed_indices"] == [4, 5]
        assert saved["kinetic_sweep"]["solver_invocations"] == 0
        assert visualize("load", path)["document"] == split["plot"]["document"]
        exported = visualize("export", path, output_stem="partial", formats=["svg"])
        assert exported["figure_identity"] == saved["figure_identity"]
        selection = source["snapshot_page"]["inspect"]["kinetic_sweep"]
        selection["potential_scale"] = "RHE"
        template["arguments"].update(project_root=str(project), path="series.csv")
        template["arguments"]["task"]["since_token"] = token
        assert template["arguments"]["task"] == source
        table = call_mcp_tool(server, "chem_compute_call_tool", template, next(numbers))["result"]
        data = project / "series.csv"
        assert table["status"] == "saved" and sha256(data.read_bytes()).hexdigest() == table["sha256"]
        with data.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert [int(row["index"]) for row in rows] == list(range(6))
        assert rows[3]["native_potential_scale"] == "SHE" and rows[3]["potential_scale"] == "RHE"
        assert float(rows[3]["potential_v"]) == pytest.approx(displacement)
        assert float(rows[3]["value"]) == rhe["table"][3]["value"]
        assert rows[3]["snapshot_token"] == token and rows[3]["value_unit"] == "1/reference site"
        assert rows[4]["value"] == "" and rows[4]["reason"] == rhe["table"][4]["reason"]
        assert visualize(operation, "series.csv", task=source, format="csv")["status"] == "blocked"
        selection["species"] = "absent"
        unavailable = visualize(operation, "series.csv", task=source, format="csv", base_sha256=table["sha256"])
        assert unavailable["status"] == "blocked"
        assert sha256(data.read_bytes()).hexdigest() == table["sha256"]


def test_snapshot_conflicts_and_receipts_stay_local_even_on_sparse_grid():
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, recorded_sweep

    def record(value, receipt="one"):
        rows = [
            dict(index=i, temperature_k=300, potential_v=i * 0.01, ph=0, potential_scale="SHE",
                 status="evaluated", prediction=dict(steady_window="within_tolerance", coverage={"H*": y}))
            for i, y in ((3, value), (4, 0.3))
        ]
        sweep = dict(
            type="open_condition_sweep", condition_context=dict(time_s=1, potential_scale="SHE"),
            grid_sha256="c" * 64, total_conditions=10**9, normalization="per_reference_site",
            periodic_state=dict(reference_evidence=receipt), offset=3, attempted_conditions=2, conditions=rows,
        )
        return dict(parents={}, result=dict(status="ok", required_followups=[sweep]))

    records = dict(a=record(0.1), b=record(0.2), other=record(0.1, "two"))
    keys = {*records, "missing"}
    opts = RecordedSweep(axis="potential_v", species="H*", metric="coverage", include_table=True, include_plot=True)
    projected = recorded_sweep(opts, "a", keys, records)
    assert projected["status"] == "partial" and projected["usable_conditions"] == 1
    assert projected["missing_ranges"] == [[0, 2], [5, 10**9 - 1]]
    assert projected["excluded_pages"] == {"other": "different_grid_or_reference", "missing": "shard_unavailable"}
    assert projected["conflict_indices"] == [3] and projected["duplicate_indices"] == [4]
    assert projected["table"][0]["value"] is None and projected["plot"]["omitted_indices"] == [3]
    assert projected["series"][0]["minimum"] == projected["series"][0]["maximum"] == dict(
        index=4, axis_value=0.04, value=0.3, steady_window="within_tolerance",
    )


def test_csv_keeps_net_and_gross_separate_with_the_declared_selectivity_basis():
    from chem_compute_campaign.kinetic_sweep_artifact import sweep_csv
    from chem_compute_campaign.kinetic_sweep_report import RecordedSweep, recorded_sweep

    options = RecordedSweep(
        axis="temperature_k", species="A", metric="net_product_selectivity",
        electron_equivalents={"A": 2.0, "B": 6.0}, include_table=True,
    )
    point = dict(
        index=0, temperature_k=300, potential_v=None, potential_scale=None, ph=None,
        status="evaluated", prediction=dict(
            reservoir_production_per_site_s={"A": 2.0, "B": 1.0},
            reservoir_formation_per_site_s={"A": 5.0, "B": 7.0},
            flux_resolution_per_site_s={"A": 1e-10, "B": 1e-10},
            steady_window="within_tolerance",
        ),
    )
    page = dict(
        type="open_condition_sweep", condition_context=dict(time_s=1), conditions=[point],
        grid_sha256="c" * 64, total_conditions=1, normalization="per_reference_site",
        offset=0, attempted_conditions=1,
    )
    record = dict(parents={}, result=dict(status="ok", required_followups=[page]))
    report = recorded_sweep(options, "source", {"source"}, {"source": record})
    row, = csv.DictReader(io.StringIO(sweep_csv(report, "a" * 64)))
    assert float(row["value"]) == 0.4 and row["leader"] == "B"
    assert float(row["net_per_site_s"]) == 2 and float(row["gross_formation_per_site_s"]) == 5
    assert float(row["denominator_per_site_s"]) == 10
    assert row["denominator_unit"] == "electron equivalents/(reference site s)"
    assert json.loads(row["electron_equivalents"]) == {"A": 2.0, "B": 6.0}
    assert row["sampled_endpoints_support"] == "False"


def test_page_options_do_not_infer_unsaved_metrics_or_expand_large_grids():
    from chem_compute_campaign.kinetic_sweep_report import recorded_options

    page = dict(offset=123, attempted_conditions=1, total_conditions=10**9,
                conditions=[dict(status="evaluated", temperature_k=400, ph=None, potential_v=None,
                                 prediction=dict(coverage={str(i): 0.0 for i in range(200)}))])
    assert recorded_options(page)["status"] == "missing_reference_context"
    page.update(condition_context={"time_s": 1})
    options = recorded_options(page)
    assert set(options["axes"]) == {"temperature_k"} and options["potential_scale"] is None
    assert set(options["metrics"]) == {"coverage"}
    coverage = options["metrics"]["coverage"]
    assert coverage["species_count"] == 200 and len(coverage["species"]) < 200
    assert len(json.dumps(options)) < 1024


def test_stdio_recorded_controls_from_guide_keep_zero_and_unavailable_distinct(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    numbers = count(2)
    with start_mcp_server("compute", env_overrides=env) as server:
        initialize_mcp(server)
        binding = call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, next(numbers))["skill_binding"]
        entry = Path(binding["root"]) / binding["guide"]

        def guide(*args):
            cmd = [sys.executable, "-B", str(entry), *args, "--json"]
            return json.loads(subprocess.check_output(cmd, cwd=tmp_path))

        def invoke(question):
            hit, = guide("--examples", question, "--limit", "1")
            assert hit["tool"] == TOOL and hit["server"] == "compute"
            return guide("--example", hit["id"])["template"]

        batch = invoke("速率控制度")
        created = call_mcp_tool(server, TOOL, batch, next(numbers))
        assert created["status"] == "ok", str(created)[:400]
        request = invoke("已保存的动力学控制度表图")
        task = request["task"]
        task["since_token"] = created["snapshot_token"]
        inspect = task["snapshot_page"]["inspect"]
        opts = inspect.pop("kinetic_sweep")

        def read():
            reply = call_mcp_tool(server, TOOL, request, next(numbers))
            assert reply["solver_invocations"] == reply["snapshot_io"]["written_bytes"] == 0
            return reply

        choices = read()["kinetic_sweep_options"]["metrics"]
        rate = "degree_of_rate_control"
        share = "degree_of_selectivity_control"
        for metric in (rate, share):
            assert choices[metric]["pair_count"] == 6
            assert dict(species="B", transition_state="outC") in choices[metric]["pairs"]
        inspect["kinetic_sweep"] = opts
        report = read()["kinetic_sweep"]
        assert report["status"] == "partial"
        assert report["value_unit"] == "dimensionless"
        assert report["omitted_reasons"] == {"net_flux_below_resolution": 2}
        doc = report["plot"]["document"]
        assert "outC" in doc["y_axis"]["label"]
        assert [p["y"] for p in doc["datasets"][0]["points"]] == pytest.approx([-0.5, -0.5])
        assert doc["datasets"][0]["source"]["point_sources"]["0"]["net_molar_products"] == ["B", "C"]
        args = dict(operation="from_kinetic_sweep", project_root=str(project), path="controls.csv",
                    task=task, format="csv")
        spec = dict(server="visualization", tool="visualization_scientific_plot", arguments=args)
        call_mcp_tool(server, "chem_compute_call_tool", spec, next(numbers))
        with (project / "controls.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert rows[0]["transition_state"] == "outC" and float(rows[0]["step_ev"]) == 1e-5
        assert float(rows[0]["value"]) == pytest.approx(-0.5)
        assert rows[1]["value"] == "" and rows[1]["reason"] == "net_flux_below_resolution"
        for metric, product, ts, expected in (
            (share, "B", "in", 0), (rate, "B", "in", 0.5), (rate, "B", "outC", -0.25),
            (rate, "C", "outC", 0.75), (share, "C", "outC", 0.5),
        ):
            opts.update(metric=metric, species=product, transition_state=ts, include_plot=False)
            table = read()["kinetic_sweep"]["table"]
            assert [row["value"] for row in table[::2]] == pytest.approx([expected, expected], abs=1e-7)
            assert all(row["value"] is None for row in table[1::2])
        opts["transition_state"] = "missing"
        assert read()["kinetic_sweep"]["usable_conditions"] == 0


def test_control_projection_is_specific_to_the_reviewed_target():
    from chem_compute_campaign.kinetic_sweep import SweepPlot

    metric = "degree_of_rate_control"
    opts = dict(axis="temperature_k", species="B", metric=metric, transition_state="release")
    plot = SweepPlot.model_validate(opts).resolved({})
    review = dict(status="consistent_sampled_endpoints", product="B", step_ev=1e-5,
                  degree_of_rate_control={"release": -0.2})
    row = dict(prediction=dict(steady_review=review))
    assert plot.project(row)["prediction"][metric] == {"B": -0.2}
    other = plot.model_copy(update={"species": "C"})
    assert other.project(row)["reason"] == "control_not_recorded_for_product_and_ts"
    assert plot.project(dict(prediction={}))["reason"] == "steady_review_not_recorded"
    review["status"] = "unresolved"
    assert plot.project(row)["reason"] == "steady_review_unresolved"
    with pytest.raises(ValueError, match="transition_state_required"):
        plot.model_copy(update={"transition_state": None}).resolved({})
    with pytest.raises(ValueError, match="product_set_requires"):
        plot.model_copy(update={"metric": "degree_of_selectivity_control", "products": ["B", "Z"]}).resolved({})
