"""A leave-group refit is not an independent experiment or the training prediction."""

import math
from itertools import count

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from test_kinetics_inference import TRUTH
from test_kinetics_inference import problem as problem


def test_reopen_fit_by_condition_without_reapplying_the_model(problem, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    problem["settings"]["starts"] = 1
    for p in problem["parameters"]:
        p["initial_ev"] = TRUTH[p["id"]]
    for cond in problem["conditions"]:
        if cond["id"] == "low":
            cond["observation_correlation"] = [[1., .5], [.5, 1.]]
            cond["observations"][0]["value"] += .002
        elif cond["partition"] == "holdout":
            cond["observations"][1]["value"] *= 1.04
    item = dict(task_id="fit", task_family="microkinetics", gate_status="PASS",
                handoff=dict(model="fit_kinetics", document=problem, max_forward_solves=5000))
    scope = dict(task_family="bridge_batch", project_id="test", source_ref="synthetic", batch_ref="fit-audit",
                 changes_only=True)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(project), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path / "data"))
    with start_mcp_server("compute", env_overrides=env) as process:
        initialize_mcp(process)
        numbers = count(2)

        def call(**parts):
            return call_mcp_tool(process, "chem_compute_campaign_plan_followups",
                                 dict(task=scope | parts), next(numbers))

        initial = call(items=[item], detail_ids=["fit"])
        assert initial["status"] == "ok", initial.get("caveats")
        fit = initial["details"]["fit"]["required_followups"][0]
        assert fit["status"] == "converged", list(fit)
        scope["since_token"] = initial["snapshot_token"]

        def inspect(**options):
            reply = call(snapshot_page=dict(inspect=dict(task_id="fit", **options)))
            assert reply.get("solver_invocations") == 0, reply.get("blockers")
            assert reply["snapshot_io"]["written_bytes"] == 0
            return reply

        available = inspect()
        assert "kinetic_fit_options" in available, list(available)
        assert "input" not in available and "details" not in available
        assert available["kinetic_fit_options"]["condition_count"] == 3
        held = inspect(kinetic_fit=dict(condition_id="withheld", offset=1, limit=1))["kinetic_fit"]
        assert held["partition"] == "holdout" and held["next_offset"] == 2
        assert held["problem_sha256"] == fit["problem_sha256"]
        row, = held["rows"]
        assert row["id"] == "B-flux" and "omitted_group" not in row
        assert row["effective_source"]["kind"] == "synthetic"
        assert row["sigma_basis"] == "natural_log"
        assert row["weighted_residual"] == pytest.approx(
            math.log(row["predicted"] / row["observation"]["value"]) / .08)
        assert row["residual_in_reported_unit"] == pytest.approx(row["predicted"] - row["observation"]["value"])
        example = skill_example("chem-reaction-kinetics", "chem_compute_campaign_plan_followups",
                                case="recorded-fit-residuals")["task"]
        example["since_token"] = scope["since_token"]
        assert {k: example[k] for k in scope} == scope
        train = inspect(kinetic_fit=example["snapshot_page"]["inspect"]["kinetic_fit"])["kinetic_fit"]
        assert train["partition"] == "training"
        assert train["omitted_group"]["withheld_group"] == "low"
        assert train["omitted_group"]["fitting_groups"] == ["high"]
        a, b = train["rows"]
        assert b["whitened_residual"] == pytest.approx(
            (b["weighted_residual"] - .5*a["weighted_residual"])/math.sqrt(.75))
        assert a["omitted_group"]["residual_in_reported_unit"] == pytest.approx(-.002, abs=1e-7)
        document = train["plot"]["document"]
        left, right = document["datasets"]
        assert "synthetic" in document["title"]
        assert b["whitened_index"] == 1
        assert left["points"][1]["y"] == b["weighted_residual"]
        assert right["points"][0]["y"] == a["omitted_group"]["weighted_residual"]
        assert left["source"]["point_sources"]["B-flux"]["effective_source"]["kind"] == "synthetic"
        args = dict(operation="validate", document=document)
        checked = call_mcp_tool(process, "chem_compute_call_tool", dict(
            server="visualization", tool="visualization_scientific_plot", arguments=args,
        ), next(numbers))["result"]
        assert checked["figure_identity"] == train["plot"]["figure_identity"]

    from chem_compute_campaign.kinetic_fit_review import FitReview, fit_review

    # Reopen pre-existing partial receipts without manufacturing holdout scores.
    pick = FitReview(condition_id="withheld", include_plot=True)
    holdout = fit["independent_validation"]["conditions"][0]
    for row in holdout["observations"]:
        row.update(valid_for_scoring=False, steady_check={"status": "not_steady"})
        row.pop("whitened_residual")
    holdout.update(status="steady_unresolved", metrics=None)
    unresolved = fit_review(fit, pick)
    assert unresolved["status"] == "steady_unresolved"
    assert "document" not in unresolved["plot"]
    assert "whitened_residual" not in unresolved["rows"][0]
    holdout.pop("observations")
    holdout.update(status="prediction_failed", error={"reason": "fixture"})
    failed = fit_review(fit, pick)
    assert not failed["rows"] and failed["error"] == {"reason": "fixture"}
    assert fit_review(dict(fit, status="paused"), pick)["reason"] == "fit_not_converged"
    fit.pop("input_conditions")
    assert fit_review(fit, pick)["reason"] == "condition_rows_not_saved_in_summary"


def test_recorded_parameter_response_undoes_training_whitening_before_paging(problem, tmp_path, monkeypatch):
    from _mcp_router_helpers import load_mcp_module
    from chem_compute_campaign.kinetic_fit_review import FitReview, fit_review
    from test_kinetics_inference import analytic

    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    run = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    problem["settings"].update(starts=1, cross_validate=False, holdout_intervals=True)
    for parameter in problem["parameters"]:
        parameter["initial_ev"] = TRUTH[parameter["id"]]
    low, _, withheld = problem["conditions"]
    low["observation_correlation"] = [[1., .6], [.6, 1.]]
    low["observations"][1]["noise"]["repeats"] = 4
    item = dict(task_id="fit", task_family="microkinetics", gate_status="PASS",
                handoff=dict(model="fit_kinetics", document=problem, max_forward_solves=5000))
    scope = dict(task_family="bridge_batch", project_id="test", source_ref="synthetic",
                 batch_ref="fit-gradient", changes_only=True)
    initial = run(dict(task=dict(scope, items=[item], detail_ids=["fit"])))
    assert initial["status"] == "ok"
    fit = initial["details"]["fit"]["required_followups"][0]
    scope["since_token"] = initial["snapshot_token"]

    def reopen(condition, offset, param):
        pick = dict(condition_id=condition, offset=offset, limit=1, parameter_id=param)
        reply = run(dict(task=dict(scope, snapshot_page=dict(inspect=dict(task_id="fit", kinetic_fit=pick)))))
        assert reply.get("solver_invocations") == 0, reply.get("caveats")
        assert reply["snapshot_io"]["written_bytes"] == 0
        return reply["kinetic_fit"]

    for source in [low, withheld]:
        for parameter in ["exit_ts", "surface_g"]:
            def independent(shift, source=source, parameter=parameter):
                values = fit["parameter_values_ev"].copy()
                values[parameter] += shift
                coverage, _, flow = analytic(source["network"], values)
                return coverage(1.) / .8, math.log(flow(coverage(1.))["B"])

            h = 1e-6
            plus, minus = independent(h), independent(-h)
            for i, target in enumerate(["prediction", "ln_prediction"]):
                page = reopen(source["id"], i, parameter)
                assert page["parameter"]["id"] == parameter
                assert page["parameter"]["value_ev"] == fit["parameter_values_ev"][parameter]
                row, = page["rows"]
                response = row["parameter_response"]
                assert response["target"] == target
                assert response["unit"] == row["sigma_basis"]
                assert response["value_per_ev"] == pytest.approx((plus[i]-minus[i])/(2*h), rel=1e-5)
                assert "weighted_jacobian_per_ev" not in str(page)
    _verify_fitted_control(run, scope, fit, withheld)
    pick = FitReview(condition_id="low", parameter_id="exit_ts")
    next(r for r in fit["input_conditions"] if r["id"] == "low").pop("observation_correlation")
    rows = fit_review(fit, pick)["rows"]
    assert all("value_per_ev" not in row["parameter_response"] for row in rows)
    fit.pop("holdout_intervals")
    row = fit_review(fit, FitReview(condition_id="withheld", parameter_id="exit_ts"))["rows"][0]
    assert row["parameter_response"]["status"] == "unavailable"


def _verify_fitted_control(run, scope, fit, withheld):
    from scipy.constants import Boltzmann, elementary_charge

    review = dict(initials=[{"*": .8, "X*": 0}], coverage_tolerance=1e-7, product="B", step_ev=1e-5)
    link = dict(task_id="fit", condition_id="withheld", max_validation_weighted_rmse=.001)

    def child(name, **changes):
        return dict(task_id=name, task_family="microkinetics", gate_status="PASS", depends_on=["fit"],
                    fit_from_task=link, handoff=dict(model="open", steady_review=review, **changes))

    batch = [child("steady"), child("early", time_s=.01), child("override", steps=[]), child("late", time_s=17)]
    result = run(dict(task=dict(scope, changes=batch, detail_ids=[row["task_id"] for row in batch])))
    assert result["reused"] == 1
    saved = result["details"]
    assert saved["steady"]["status"] == "ok", saved["steady"]["caveats"]
    prediction, = saved["steady"]["required_followups"]
    evidence = prediction["fit_evidence"]
    assert evidence["problem_sha256"] == fit["problem_sha256"]
    assert evidence["control_basis"]["parameter_targets"]["exit_ts"] == ["B_exit", "C_exit"]
    assert not evidence["model_applicability"]["holdout_includes_output_endpoint"]
    responses = prediction["steady_review"]["degree_of_rate_control"]
    kt = Boltzmann * withheld["network"]["steps"][0]["temperature_k"] / elementary_charge
    values = fit["parameter_values_ev"]

    def flux(h):
        # Perturb only B_exit. The fitted exit_ts shifts both exits.
        g = values["surface_g"]
        a = math.exp(-.77 / kt)
        b = math.exp(-(.78 + values["exit_ts"] + h) / kt)
        c = math.exp(-(.80 + values["exit_ts"]) / kt)
        feed = .75*a + .04*b + .13*c
        theta = feed / (feed + (a+b+c)*math.exp(g/kt))
        return b * (math.exp(g/kt)*theta - .04*(1-theta))

    step = review["step_ev"]
    assert responses["B_exit"] == pytest.approx(kt * math.log(flux(-step)/flux(step))/(2*step), abs=1e-6)
    early, = saved["early"]["required_followups"]
    assert early["steady_review"]["status"] == "unresolved"
    assert "degree_of_rate_control" not in early["steady_review"]
    assert "fit_replay_uses_bound_condition" in str(saved["override"]["caveats"])
    assert "fit_replay_time_outside_bound_horizon" in str(saved["late"]["caveats"])
