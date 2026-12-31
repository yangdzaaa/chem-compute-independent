"""Fit a measurement sheet from a project, then inspect the exact saved observations."""

import csv
from hashlib import sha256
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_kinetics_inference import TRUTH, analytic, network
from test_kinetics_inference import problem as problem

TOOL = "chem_compute_campaign_plan_followups"


def test_project_sheet_and_archived_replay(problem, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    path = project / "observations.csv"
    problem["settings"].update(starts=1, cross_validate=False)
    problem["settings"]["experiment_design"] = dict(candidates=[
        dict(id="trial-310", training_template="low", temperature_k=310.),
    ])
    for p in problem["parameters"]:
        p["initial_ev"] = TRUTH[p["id"]]
    channels = {}
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "id", "channel", "end_s", "measurement", "sigma", "unit"])
        for condition in problem["conditions"]:
            for obs in condition.pop("observations")[:2]:
                channel = obs["id"]
                channels[channel] = dict(mode="instantaneous", observable=obs["observable"],
                                         noise_model=obs["noise"]["model"])
                writer.writerow([condition["id"], channel, channel, 1., obs["value"],
                                 obs["noise"]["sigma"], obs["observable"]["unit"]])
    digest = sha256(path.read_bytes()).hexdigest()
    table = dict(path=path.name, channels=channels, columns=dict(condition_id="run", value="measurement"))
    item = dict(task_id="fit", task_family="microkinetics", gate_status="PASS",
                handoff=dict(model="fit_kinetics", document=problem, observation_table=table, max_forward_solves=500))
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        ids = count(2)

        def call(task):
            return call_mcp_tool(process, TOOL, dict(task=task), next(ids))

        scope = dict(task_family="bridge_batch", project_id="test", source_ref="synthetic", batch_ref="sheet",
                     changes_only=True)
        one = call(item)
        assert one["status"] == "ok", one.get("caveats")
        fit = one["required_followups"][0]
        assert fit["parameter_values_ev"] == pytest.approx(TRUTH, abs=1e-7)
        assert fit["observation_table"]["sha256"] == digest
        assert fit["observation_table"]["records"] == 6
        assert "observation_table_schema" in call(dict(task_family="microkinetics", schema="fit_kinetics"))
        batch = call(dict(scope, items=[item]))
        scope["since_token"] = batch["snapshot_token"]

        def inspect():
            args = dict(task_id="fit", kinetic_fit=dict(condition_id="withheld"))
            record = call(dict(scope, snapshot_page=dict(inspect=args)))
            assert record["solver_invocations"] == record["snapshot_io"]["written_bytes"] == 0
            return record["kinetic_fit"]

        held = inspect()
        assert held["problem_sha256"] == fit["problem_sha256"]
        assert held["observation_table"]["current_source"] == "matched"
        assert held["rows"][0]["observation"]["csv_record"]["record"] == 5
        assert held["rows"][1]["sigma_basis"] == "natural_log"
        trial = dict(task_family="microkinetics", task_id="candidate", gate_status="PASS", depends_on=["fit"],
                     handoff=dict(model="open"), fit_from_task=dict(
                         task_id="fit", condition_id="low", design_id="trial-310", max_validation_weighted_rmse=.0001,
                     ))
        forward = call(dict(scope, changes=[trial], detail_ids=["candidate"]))
        child = forward["details"]["candidate"]
        assert child["status"] == "ok", child.get("caveats")
        assert forward["solver_invocations"] == forward["reused"] == 1
        output = child["required_followups"][0]
        evidence = output["fit_evidence"]
        assert evidence["problem_sha256"] == fit["problem_sha256"]
        assert evidence["parameters_ev"] == fit["parameter_values_ev"]
        assert evidence["experiment_design"]["conditions"]["temperature_k"] == 310.
        assert evidence["experiment_design"]["validation_at_design"] is False
        assert evidence["model_applicability"]["holdout_includes_output_endpoint"] is False
        exact = analytic(network(.4, 310.), values=fit["parameter_values_ev"])
        assert output["coverage"]["X*"] == pytest.approx(exact[0](1.), abs=1e-7)
        assert output["reservoir_production_per_site_s"]["B"] == pytest.approx(exact[2](exact[0](1.))["B"])
        # A copied input may be edited, but can no longer represent the
        # original spreadsheet while retaining its old record numbers.
        copied = call(dict(scope, snapshot_page=dict(inspect=dict(task_id="fit", input=True))))["input"]
        copied["task_id"] = "changed"
        copied["handoff"]["document"]["conditions"][-1]["observations"][0]["value"] += .005
        revised = call(dict(scope, changes=[copied], detail_ids=["changed"]))
        assert revised["details"]["changed"]["status"] == "BLOCK"
        assert "measurement_records_do_not_match_csv" in str(revised["details"]["changed"]["caveats"])
        assert "measurement_records_do_not_match_csv" in str(call(copied).get("caveats"))
        path.write_text(path.read_text().replace("B-flux,B-flux", "other,B-flux"))
        changed = inspect()
        assert changed["observation_table"]["current_source"] == "changed"
        assert changed["rows"] == held["rows"]
        details = call(dict(scope, changes=[], detail_ids=["fit"]))
        assert details["solver_invocations"] == 0
        previous = details["details"]["fit"]["required_followups"][0]
        assert previous["observation_table"]["current_source"] == "changed"
        table["sha256"] = digest
        assert "observation_table_sha256_mismatch" in str(call(item).get("caveats"))
        path.unlink()
        assert inspect()["observation_table"]["current_source"] == "unavailable"
        assert call(item)["status"] == "BLOCK"
        table["path"] = "../observations.csv"
        assert call(item)["status"] == "BLOCK"


def test_declared_reported_units_time_and_specific_bad_rows():
    from chem_compute_campaign.kinetic_measurement_table import bind_table

    table = dict(path="points.csv", channels={
        "share": dict(
            mode="window_mean", noise_model="gaussian",
            observable=dict(kind="selectivity", product="B", products=["B", "C"], unit="fraction"),
            conversion=dict(unit="%", units_per_model_unit=100., source="fraction to percent"),
        ),
    })
    condition = dict(id="one", source=dict(kind="synthetic", ref="fixture"))
    handoff = dict(document=dict(conditions=[condition]), observation_table=table)
    header = "id,condition_id,channel,value,sigma,unit,start_s,end_s,repeats\n"
    row = "s1,one,share,42.7,1.6,%,0.25,1.2,4\n"

    def parse(content):
        def read(_path):
            return dict(content=content, hash=sha256(content.encode()).hexdigest())
        return bind_table(handoff, read)["document"]["conditions"][0]["observations"]

    obs, = parse(header + row)
    assert obs["value"] == 42.7 and obs["conversion"]["units_per_model_unit"] == 100.
    assert obs["time"] == dict(mode="window_mean", start_s=.25, end_s=1.2)
    assert obs["noise"]["repeats"] == 4 and obs["noise"]["sigma"] == 1.6
    assert "observations" not in condition
    for content, reason in [
        (header + row.replace("%", "fraction"), "measurement_unit_mismatch"),
        (header + row.replace("one", "unknown"), "unknown_measurement_condition_or_channel"),
        (header + row.replace("42.7", "nan"), "invalid_measurement_record"),
        (header + row.replace("1.6", ""), "invalid_measurement_record"),
        (header + row.replace("0.25", "1.5"), "invalid_measurement_record"),
        (header + row.replace("42.7", "42,7"), "measurement_csv_row_width"),
        (header, "missing_measurements_for_declared_condition"),
        (header.replace("value", "unit") + row, "expected_distinct_csv_headers"),
    ]:
        with pytest.raises(ValueError, match=reason):
            parse(content)
    condition["observations"] = []
    with pytest.raises(ValueError, match="choose_inline"):
        parse(header + row)
