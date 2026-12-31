"""Recover an editable multi-series report from persisted condition pages, not solver inputs."""

from itertools import count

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

        def visualize(operation, **kwargs):
            args = dict(operation=operation, project_root=str(project), path="series.plot.json", **kwargs)
            spec = dict(server="visualization", tool="visualization_scientific_plot", arguments=args)
            return call_mcp_tool(server, "chem_compute_call_tool", spec, next(numbers))["result"]

        figure = curve["plot"]
        saved = visualize("save", document=figure["document"])
        assert saved["status"] == "saved", saved
        exported = visualize("export", output_stem="series", formats=["svg"])
        assert exported["figure_identity"] == figure["figure_identity"]
        artifact, = exported["artifacts"]
        assert b"<svg" in (project / artifact["path"]).read_bytes()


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
