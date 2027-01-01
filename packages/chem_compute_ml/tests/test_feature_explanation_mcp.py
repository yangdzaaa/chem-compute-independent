"""Source stdio validation from the CHON producer to explanation readback."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import pytest
from chem_compute_ml.feature_explanation_output import read_explanation_export
from chem_compute_ml.matrix_regression import digest


def test_tuned_electronic_model_explanation_skill_through_stdio(tmp_path, monkeypatch):
    pytest.importorskip("optuna", exc_type=ImportError)
    pytest.importorskip("shap", exc_type=ImportError)
    from itertools import count

    import jsonschema

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_regression_chain import matrix, training

    tool = "ml_train_evaluate_predictions"
    skill = "chem-ml-real-compute-runbook"
    fit_example = skill_example(skill, tool, case="optuna-grouped-tuning")
    explanation_example = skill_example(skill, tool, case="tree-shap")
    regression = dict(training(), tuning=fit_example["request"]["tuning"])
    regression["tuning"].update(
        n_trials=3, inner_folds=2, search_space={"max_depth": [1, 2], "min_samples_leaf": [1]}
    )
    explanation_example["project_root"] = str(tmp_path)
    options = dict(
        explanation_example["request"], regression=regression, local_sample_ids=["s0", "s2"],
        include_shap_interactions=True, comparison_holdouts=["element", "parent_id"],
        ablate=True, bootstrap_repeats=0, show_cache_status=True,
    )
    env = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        CHEM_COMPUTE_AUTHORITY_DB="", CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
    )
    with ExitStack() as stack:
        process = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(process.terminate)
        initialize_mcp(process)
        ids = count(2)
        assert "ml-train" in call_mcp_tool(
            process, "chem_compute_list_servers", {"compact": True}, next(ids)
        )["servers"]
        (definition,) = call_mcp_tool(
            process, "chem_compute_list_tools", dict(server="ml-train", tool=tool, detail="full"),
            next(ids),
        )["tools"]
        variants = definition["inputSchema"]["properties"]["request"]["oneOf"]
        (explanation_schema,) = [
            variant for variant in variants
            if variant.get("properties", {}).get("operation", {}).get("const") == "feature_explanation_v1"
        ]
        assert "include_shap_interactions" in explanation_schema["properties"]

        def invoke(request):
            args = dict(explanation_example, request=request)
            jsonschema.validate(args, definition["inputSchema"])
            return call_mcp_tool(
                process, "chem_compute_call_tool",
                dict(server="ml-train", tool=tool, arguments=args), next(ids),
            )["result"]

        def receipt(request):
            response = invoke(request)
            assert response["status"] == "ok", response.get("message")
            return response["receipt"]

        def bound(base, fit):
            return dict(base, regression_receipt=fit, expected_regression_receipt_sha256=digest(fit))

        started = perf_counter()
        fit = receipt(regression)
        fit_seconds = perf_counter() - started
        assert "tuned_explanation_requires_pinned_regression_receipt" in invoke(options)["message"]
        pinned = bound(options, fit)
        started = perf_counter()
        oof = receipt(pinned)
        explained_seconds = perf_counter() - started
        assert oof["scope_evidence"]["reference_prediction_rows_checked"] == 4
        assert oof["holdout_comparisons"]["parent_id"]["status"] == "blocked"
        assert oof["holdout_comparisons"]["element"]["status"] == "descriptive"
        for row in oof["local"]:
            assert row["shap_interactions"]["status"] == "checked"
            assert row["element_support"]["status"] == "unseen_in_fit"
        for fold, report in zip(oof["fold_reports"], fit["tuning"], strict=False):
            assert fold["tuning_replay"]["parameters"] == report["best_params"]
            assert fold["tuning_replay"]["best_mean_inner_fold_group_macro_mae"] == report["best_value"]
        damaged = deepcopy(fit)
        damaged["tuning_checkpoint"]["fold:0"]["trials"][0]["fold_mae"][0] += 1
        assert "reference_tuning_checkpoint_digest_mismatch" in invoke(bound(options, damaged))["message"]
        swapped = deepcopy(fit)
        swapped["tuning"][0], swapped["tuning"][1] = swapped["tuning"][1], swapped["tuning"][0]
        assert "invalid_reference_tuning_report" in invoke(bound(options, swapped))["message"]
        parents = receipt(dict(regression, leave_out_by="parent_id", folds=None))
        compared_request = dict(
            pinned, comparison_tuning_receipts={
                "parent_id": dict(receipt=parents, expected_sha256=digest(parents)),
            },
            detail_holdout="parent_id",
        )
        compared = receipt(compared_request)
        for local in compared["local"]:
            assert local["holdout_stability"]["parent_id"]["status"] == "compared"
            assert local["holdout_stability"]["parent_id"]["element_support"]["training_rows"] == 1
        assert all(
            fold["tuning_replay"]["report_sha256"] == digest(report)
            for fold, report in zip(compared["holdout_comparisons"]["parent_id"]["fold_reports"],
                                    parents["tuning"], strict=False)
        )
        invalid_comparison = deepcopy(compared_request)
        invalid_comparison["comparison_tuning_receipts"]["parent_id"]["expected_sha256"] = "f" * 64
        invalid_comparison.pop("detail_holdout")
        recovered = receipt(invalid_comparison)
        assert recovered["holdout_comparisons"]["parent_id"] == {
            "status": "blocked", "reason": "comparison_tuning_receipt_digest_mismatch",
        }
        assert recovered["metrics"] == compared["metrics"]
        tampered = deepcopy(pinned)
        tampered["regression_receipt"]["tuning"][0]["best_params"]["max_depth"] = 3
        assert "regression_receipt_digest_mismatch" in invoke(tampered)["message"]
        tampered["expected_regression_receipt_sha256"] = digest(tampered["regression_receipt"])
        assert "reference_tuning_best_trial_mismatch" in invoke(tampered)["message"]
        started = perf_counter()
        warm = receipt(dict(
            pinned, expected_analysis_sha256=oof["analysis_sha256"],
            expected_page_sha256=oof["page_sha256"], export_format="json",
        ))
        warm_seconds = perf_counter() - started
        assert warm["cache_status"] == "hit"
        assert read_explanation_export(
            warm, expected_sha256=warm["export"]["sha256"], expected_page_sha256=oof["page_sha256"],
        )["local"] == oof["local"]

        test_opts = dict(
            options, scope="independent_test", local_sample_ids=["s7"], comparison_holdouts=[],
            replay_model=True, expected_artifact_sha256=fit["artifact_sha256"],
        )
        baseline = receipt(bound(test_opts, fit))
        wrong_artifact = deepcopy(fit)
        wrong_artifact["artifact"]["tuning"][-1]["best_value"] += 0.1
        wrong_artifact["artifact_sha256"] = digest(wrong_artifact["artifact"])
        assert "portable_forest_refit_drift" in invoke(bound(dict(
            test_opts, expected_artifact_sha256=wrong_artifact["artifact_sha256"],
        ), wrong_artifact))["message"]
        shuffled = deepcopy(regression)
        shuffled["labels"][7]["label"] += 100
        changed = receipt(shuffled)
        assert "reference_request_drift" in invoke(bound(
            dict(test_opts, regression=shuffled), fit,
        ))["message"]
        rebuilt = receipt(bound(dict(
            test_opts, regression=shuffled, expected_artifact_sha256=changed["artifact_sha256"]
        ), changed))
        assert baseline["local"] == rebuilt["local"]
        assert baseline["metrics"]["model"]["row_mae"] != rebuilt["metrics"]["model"]["row_mae"]

        states, _, width, _ = [column["name"] for column in fit["artifact"]["features"]]
        candidate = dict(
            feature_matrices=[matrix(20, 3, offset=20), matrix(80, 2, offset=79)],
            contexts={f"s{i}": dict(
                material_id=f"novel{i}", parent_id=f"novel{i}", composition="FeO", species="O",
                coverage_ml=0.25, reference="clean+O", settings_hash="pbe-450", element="Fe",
            ) for i in (20, 21, 22, 80, 81)},
            pairs=[dict(left="s20", right="s21", require_shared_parent=True)],
            ratios=[dict(
                numerator=states, denominator=width,
                minimum_abs_denominator=1e-6, same_unit_only=True,
            )],
            ranking=dict(
                removed_features=[states],
                k=1, degeneracy=0.1,
            ),
        )
        for sample in ("s80", "s81"):
            candidate["contexts"][sample].update(element="Zn", composition="FeOZn")
        final = dict(test_opts, scope="training", local_sample_ids=["s0"],
                     candidate_explanation=candidate)
        ranked = receipt(bound(final, fit))["portable_replay"]["candidates"]
        assert ranked["model_reference"]["final_tuned_parameters"] == fit["tuning"][-1]["best_params"]
        assert ranked["pairs"][0]["comparability_reasons"] == ["shared_parent_unverified"]
        assert ranked["pairs"][0]["descriptor_ratios"][0]["left"]["reason"] == "descriptor_units_differ"
        assert ranked["ranking"]["scoring"] == dict(eligible_candidates=3, fit_executed=True)
        cohorts = {cohort["context"][0]: cohort for cohort in ranked["ranking"]["cohorts"]}
        assert cohorts["FeO"]["boundary_after"]["gap"] == 0
        assert cohorts["FeOZn"]["reasons"] == [
            "element_outside_training_coverage",
        ]
        assert ranked["records"][0]["prediction_interval"] == dict(
            status="candidate_calibration_stratum_unverified", lower=None, upper=None,
        )
        assert ranked["records"][-1]["element_support"]["status"] == "unseen_in_fit"
        rescored = receipt(bound(dict(
            final, regression=shuffled, expected_artifact_sha256=changed["artifact_sha256"],
        ), changed))["portable_replay"]["candidates"]
        assert rescored["records"] == ranked["records"]
        assert rescored["ranking"] == ranked["ranking"]
        strict = deepcopy(final)
        strict["candidate_explanation"].pop("ranking")
        strict["candidate_explanation"]["domain_policy"] = "supported_only"
        screened = receipt(bound(strict, fit))["portable_replay"]["candidates"]["records"]
        assert screened[-1]["explanation_status"] == "withheld_element_support"
        assert "prediction" not in screened[-1]
        print(f"Tuned stdio fit={fit_seconds:.4f}s replay={explained_seconds:.4f}s "
              f"warm export={warm_seconds:.4f}s bytes={len(json.dumps(oof).encode())}")


def test_multi_model_candidate_ranking_skill_through_source_stdio(tmp_path, monkeypatch):
    from itertools import count

    import jsonschema

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_feature_explanation import regression

    tool = "ml_train_evaluate_predictions"
    example = skill_example("chem-ml-real-compute-runbook", tool, case="tree-shap")
    base = regression(explicit=False)
    base.update(folds=2, export_model=True, trees=8)
    alternate = deepcopy(base)
    alternate["target"] = dict(name="free_energy", unit="kJ/mol", source="analytic")
    for row in alternate["rows"]:
        row["label"] = -row["label"]
    candidates = [
        dict(sample_id=f"candidate-{i}", values=[float(i) / 2, -float(i) / 2, 0.1, 1.0])
        for i in range(4)
    ]
    env = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        CHEM_COMPUTE_AUTHORITY_DB="", CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
    )
    with ExitStack() as stack:
        server = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(server.terminate)
        initialize_mcp(server)
        ids = count(2)

        def call(request):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(
                    server="ml-train", tool=tool,
                    arguments=dict(project_root=str(tmp_path), request=request),
                ),
                next(ids),
            )
            return response.get("result")

        assert "ml-train" in call_mcp_tool(
            server, "chem_compute_list_servers", {"compact": True}, next(ids)
        )["servers"]
        definition = call_mcp_tool(
            server, "chem_compute_list_tools", dict(server="ml-train", tool=tool, detail="full"),
            next(ids),
        )["tools"][0]
        assert "multi_model_ranking" in json.dumps(definition["inputSchema"])

        def train(request):
            response = call(request)
            assert response["status"] == "ok", response.get("message")
            return response["receipt"]

        first = train(base)
        second = train(alternate)
        request = dict(
            example["request"],
            regression=base,
            regression_receipt=first,
            expected_regression_receipt_sha256=digest(first),
            expected_artifact_sha256=first["artifact_sha256"],
            scope="training",
            replay_model=True,
            local_sample_ids=[],
            local_attribution="tree_path",
            permutation_repeats=0,
            ablate=False,
            bootstrap_repeats=0,
            candidate_limit=2,
            candidate_explanation=dict(
                candidates=candidates,
                multi_model_ranking=dict(
                    models=[
                        dict(
                            name="energy", artifact=first["artifact"],
                            expected_artifact_sha256=first["artifact_sha256"], direction="lower",
                        ),
                        dict(
                            name="free_energy", artifact=second["artifact"],
                            expected_artifact_sha256=second["artifact_sha256"], direction="lower",
                        ),
                    ],
                    k=2,
                    degeneracy=0.05,
                ),
            ),
            show_cache_status=True,
        )
        jsonschema.validate(
            dict(project_root=str(tmp_path), request=request), definition["inputSchema"]
        )
        response = call(request)
        assert response["status"] == "ok", response.get("message")
        candidates_report = response["receipt"]["portable_replay"]["candidates"]
        multi = candidates_report["multi_model_ranking"]
        assert multi["status"] == "descriptive"
        assert multi["target_units"] == {"energy": "eV", "free_energy": "kJ/mol"}
        assert multi["aggregation"] == "pareto_only_no_unit_conversion"
        assert multi["objective_conflicts"][0]["status"] == "conflicting"
        assert len(multi["records"]) == 2
        assert multi["page"] == dict(total=4, offset=0, returned=2, next_offset=2)
        assert multi["relative_decomposition"][0]["page"] == dict(
            total=0, offset=0, returned=0, next_offset=None
        )
        broken = deepcopy(request)
        broken["candidate_explanation"]["multi_model_ranking"]["models"][1][
            "expected_artifact_sha256"
        ] = "f" * 64
        degraded = call(broken)
        assert degraded["status"] == "ok"
        single = degraded["receipt"]["portable_replay"]["candidates"]["multi_model_ranking"]
        assert single["status"] == "single_objective_only"
        assert single["successful_models"] == ["energy"]
        assert "energy" in single["records"][0]["objective_scores"]

        # Exercise the exact two-objective path at its larger pool limit.
        large_pool = [
            dict(sample_id=f"large-{i:05d}", values=[0.25 * (i % 4), -0.25 * (i % 4), 0.1, 1.0])
            for i in range(10000)
        ]
        large = dict(
            request, candidate_explanation=dict(request["candidate_explanation"], candidates=large_pool),
            candidate_limit=16, cache_scope="cross_process",
        )
        started = perf_counter()
        initial = call(large)["receipt"]
        cold = perf_counter() - started
        started = perf_counter()
        final = call(dict(
            large, candidate_offset=9999, expected_analysis_sha256=initial["analysis_sha256"],
        ))["receipt"]
        next_seconds = perf_counter() - started
        initial_multi = initial["portable_replay"]["candidates"]["multi_model_ranking"]
        final_multi = final["portable_replay"]["candidates"]["multi_model_ranking"]
        assert initial_multi["page"]["total"] == 10000
        assert final_multi["records_sha256"] == initial_multi["records_sha256"]
        assert final_multi["records"][0]["sample_id"] == "large-09999"
        assert final_multi["page"]["next_offset"] is None
        assert not final_multi["records"][0]["internal_contributions"]
        assert initial_multi["pareto_front_count"] > 0
        assert final["cache_status"] == "cross_process_hit"
        assert len(json.dumps(initial).encode()) < 100_000
        print(
            f"10k two-objective source stdio cold={cold:.3f}s follow-up={next_seconds:.3f}s "
            f"receipt={len(json.dumps(initial).encode())} bytes, cache={final['cache_status']}"
        )


def test_multi_model_matrix_artifacts_keep_electronic_contract(tmp_path, monkeypatch):
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_regression_chain import matrix, training

    tool = "ml_train_evaluate_predictions"
    reg = training()
    alternate = deepcopy(reg)
    alternate["target"] = dict(name="free_energy", unit="kJ/mol", source="dft")
    for row in alternate["labels"]:
        row["label"] = -row["label"]
    skill = "chem-ml-real-compute-runbook"
    example = skill_example(skill, tool, case="tree-shap")
    fit_example = skill_example(skill, tool, case="multiobjective-fit")["request"]
    example["project_root"] = str(tmp_path)
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))
    with ExitStack() as stack:
        server = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(server.terminate)
        initialize_mcp(server)
        ids = count(2)

        def call(request):
            response = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(
                    server="ml-train", tool=tool,
                    arguments=dict(project_root=str(tmp_path), request=request),
                ),
                next(ids),
            )
            assert response["result"] is not None, (response.get("error") or {}).get("details")
            return response["result"]

        assert "ml-train" in call_mcp_tool(
            server, "chem_compute_list_servers", {"compact": True}, next(ids),
        )["servers"]
        schema = call_mcp_tool(
            server, "chem_compute_list_tools", dict(server="ml-train", tool=tool, detail="full"),
            next(ids),
        )["tools"][0]["inputSchema"]
        assert "CandidateModelObjective" in schema["$defs"]
        fit_example.update(targets=[reg, alternate], blind_objectives={})
        trained = call(fit_example)
        assert trained["status"] == "ok", trained
        bundle = trained["receipt"]["bundle"]
        assert digest(bundle) == trained["receipt"]["bundle_sha256"]
        first = call(reg)
        assert first["status"] == "ok"
        receipt = first["receipt"]
        assert bundle["models"][reg["target"]["name"]]["sha256"] == receipt["artifact_sha256"]
        supported = matrix(20, 2, offset=19)
        selection = skill_example(skill, tool, case="multiobjective-selection")["request"]
        selection.update(
            bundle=bundle, expected_bundle_sha256=trained["receipt"]["bundle_sha256"],
            feature_matrix=supported,
        )
        selection["selection"].update(
            rows=[
                dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key,
                     cost=1, element="Fe", species="O")
                for key in supported["samples"]
            ],
            objectives={
                reg["target"]["name"]: dict(direction="minimize"),
                "free_energy": dict(direction="maximize"),
            },
            front_verification=None, outside="exclude",
        )
        proposed = call(selection)
        assert proposed["status"] == "ok", proposed.get("message")
        plan = proposed["receipt"]["plan"]
        models = [
            dict(
                name=name, artifact=item["artifact"], expected_artifact_sha256=item["sha256"],
                direction="higher" if name == "free_energy" else "lower", degeneracy=0.01,
            )
            for name, item in bundle["models"].items()
        ]
        request = dict(
            example["request"],
            regression=reg,
            regression_receipt=receipt,
            expected_regression_receipt_sha256=digest(receipt),
            expected_artifact_sha256=receipt["artifact_sha256"],
            scope="training",
            replay_model=True,
            local_sample_ids=[],
            local_attribution="tree_path",
            permutation_repeats=0,
            ablate=False,
            bootstrap_repeats=0,
            candidate_explanation=dict(
                feature_matrices=[supported, matrix(30, 2)],
                pairs=[dict(left="s20", right="s21")],
                contexts={
                    key: dict(
                        material_id=key, parent_id=key, composition="FeO", species="O",
                        coverage_ml=0.25, reference="clean+O", settings_hash="pbe-450", element="Fe",
                    )
                    for key in supported["samples"]
                },
                multi_model_ranking=dict(
                    models=models,
                    k=1,
                    degeneracy=0.01,
                ),
            ),
        )
        result = call(request)
        assert result["status"] == "ok", result.get("message")
        multi = result["receipt"]["portable_replay"]["candidates"]["multi_model_ranking"]
        assert multi["status"] == "descriptive"
        assert multi["feature_association"]["shared_feature_contract"] is True
        assert multi["eligible_candidates"] == 2
        assert multi["excluded_candidates"] == 2
        (pair,) = multi["candidate_pair_tradeoffs"]
        assert pair["relationship"] == "left_dominates"
        assert pair["objectives"]["free_energy"]["unit"] == "kJ/mol"
        assert multi["objectives"]["free_energy"]["boundary"]["gap"] >= 0
        for objective in pair["objectives"].values():
            parts = objective["decomposition"]
            assert parts["prediction_delta"] == pytest.approx(
                parts["baseline_delta"] + sum(parts["contributions"].values())
            )
        bound = deepcopy(request)
        candidate_options = bound["candidate_explanation"]
        candidate_options["feature_matrices"] = [supported]
        candidate_options["multi_model_ranking"]["selection_receipt"] = dict(
            plan=plan, expected_sha256=plan["plan_sha256"], rows=selection["selection"]["rows"],
        )
        evidence = call(bound)["receipt"]["portable_replay"]["candidates"]["multi_model_ranking"]
        assert evidence["selection_evidence"]["status"] == "scores_and_pool_checked"
        assert evidence["pareto_front_ids"] == plan["pareto_front_ids"]
        bound["candidate_explanation"]["multi_model_ranking"]["selection_receipt"]["rows"][0]["cost"] += 1
        invalid = call(bound)["receipt"]["portable_replay"]["candidates"]["multi_model_ranking"]
        assert invalid["selection_evidence"]["reason"] == "selection_pool_digest_mismatch"
        assert invalid["records_sha256"] == evidence["records_sha256"]
        exported = call(dict(
            request, export_format="json", expected_page_sha256=result["receipt"]["page_sha256"],
        ))["receipt"]
        assert read_explanation_export(
            exported, expected_sha256=exported["export"]["sha256"],
            expected_page_sha256=result["receipt"]["page_sha256"],
        )["portable_replay"]["candidates"]["multi_model_ranking"] == multi


def test_cross_process_explanation_cache_reuses_and_recovers(tmp_path, monkeypatch):
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_feature_explanation import regression

    tool = "ml_train_evaluate_predictions"
    base = regression(explicit=False)
    base.update(folds=2, export_model=True, trees=8)
    example = skill_example("chem-ml-real-compute-runbook", tool, case="tree-shap")
    candidates = [
        dict(sample_id=f"cache-candidate-{i}", values=[float(i) / 2, -float(i) / 2, 0.1, 1.0])
        for i in range(2)
    ]
    environment = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path),
        CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
    )

    def start():
        server = start_mcp_server("compute", env_overrides=environment)
        initialize_mcp(server)
        sequence = count(2)

        def call(request):
            return call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(
                    server="ml-train", tool=tool,
                    arguments=dict(project_root=str(tmp_path), request=request),
                ),
                next(sequence),
            )

        return server, call

    server, call = start()
    try:
        schema = call_mcp_tool(
            server, "chem_compute_list_tools",
            dict(server="ml-train", tool=tool, detail="full"), 1,
        )
        assert "cache_scope" in str(schema["tools"][0]["inputSchema"])
        fit = call(base)["result"]["receipt"]
        request = dict(
            example["request"],
            regression=base,
            regression_receipt=fit,
            expected_regression_receipt_sha256=digest(fit),
            expected_artifact_sha256=fit["artifact_sha256"],
            scope="training",
            replay_model=True,
            local_sample_ids=[],
            local_attribution="tree_path",
            permutation_repeats=0,
            ablate=False,
            bootstrap_repeats=0,
            cache_scope="cross_process",
            show_cache_status=True,
            candidate_limit=2,
            candidate_explanation=dict(candidates=candidates),
        )
        first = call(request)["result"]
        assert first["status"] == "ok", first
        assert first["receipt"]["cache_status"] == "cross_process_miss"
    finally:
        server.terminate()
        server.wait(timeout=10)

    server, call = start()
    try:
        second = call(request)["result"]
        assert second["status"] == "ok", second
        assert second["receipt"]["cache_status"] == "cross_process_hit"
        cache_entries = list((tmp_path / ".chem-ml-feature-explanations").glob("*.json"))
        assert len(cache_entries) == 1
        entry = json.loads(cache_entries[0].read_text(encoding="utf-8"))
        entry["result"]["target"]["unit"] = "tampered"
        cache_entries[0].write_text(json.dumps(entry), encoding="utf-8")
        interrupted = cache_entries[0].with_name(f".{cache_entries[0].name[0]}-interrupted.tmp")
        interrupted.write_text('{"partial":', encoding="utf-8")
    finally:
        server.terminate()
        server.wait(timeout=10)

    with ExitStack() as stack:
        servers = [start(), start()]
        for server, _ in servers:
            stack.callback(server.wait, timeout=10)
            stack.callback(server.terminate)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(call, request) for _, call in servers]
            recovered = [future.result()["result"] for future in futures]
        assert all(item["status"] == "ok" for item in recovered)
        assert {item["receipt"]["cache_status"] for item in recovered} == {
            "cross_process_miss", "cross_process_hit",
        }
        assert all(
            item["receipt"]["page_sha256"] == first["receipt"]["page_sha256"] for item in recovered
        )
        assert not interrupted.exists()
        discarded = servers[0][1](dict(request, cache_policy="discard"))["result"]["receipt"]
        assert discarded["cache_status"] == "discarded"
        assert not cache_entries[0].exists()


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "catboost"])
def test_tuned_native_shap_interactions_from_source_stdio(family, tmp_path, monkeypatch):
    pytest.importorskip(family, exc_type=ImportError)
    pytest.importorskip("optuna", exc_type=ImportError)
    if family == "lightgbm":
        pytest.importorskip("shap", exc_type=ImportError)
    from itertools import count

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    tool = "ml_train_evaluate_predictions"
    skill = "chem-ml-real-compute-runbook"
    reg = skill_example(skill, tool, case="optuna-grouped-tuning")["request"]
    params = {
        "xgboost": {"max_depth": [2], "learning_rate": [0.25]},
        "lightgbm": {"min_child_samples": [2], "learning_rate": [0.25]},
        "catboost": {"depth": [2], "learning_rate": [0.25]},
    }
    cells = [(0., 0.), (1., 0.), (0., 1.), (1., 1.)]
    reg.update(
        model_family=family,
        export_model=True,
        trees=3,
        tuning=dict(reg["tuning"], n_trials=1, search_space=params[family]),
        features=[dict(name=name, unit="1", source="constructed") for name in ("first", "second")],
        rows=[
            dict(sample_id=f"s{i}", material_id=f"m{i}", parent_id=f"p{i}",
                 element="Fe" if (i // 4) % 2 == 0 else "Ni", rotation_group=f"p{i}",
                 source_sha256=digest(f"s{i}"), task_id=f"job-{i}", species="O",
                 values=[cells[i % 4][0] + 0.01 * i, cells[i % 4][1] + 0.015 * i],
                 label=3. + cells[i % 4][0] * cells[i % 4][1] + 0.01 * i)
            for i in range(24)
        ],
    )
    options = skill_example(skill, tool, case="tree-shap")["request"]
    options.update(
        scope="training", regression=reg, replay_model=True, local_attribution="native_tree_shap",
        local_sample_ids=["s0", "s1", "s2", "s3"], include_shap_interactions=True,
    )
    env = dict(
        CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
        CHEM_COMPUTE_AUTHORITY_DB="", CHEM_COMPUTE_TASK_AUTHORITY_DSN="",
    )
    with ExitStack() as stack:
        process = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(process.terminate)
        initialize_mcp(process)
        ids = count(2)
        assert "ml-train" in call_mcp_tool(
            process, "chem_compute_list_servers", {"compact": True}, next(ids),
        )["servers"]
        (definition,) = call_mcp_tool(
            process, "chem_compute_list_tools", dict(server="ml-train", tool=tool, detail="full"),
            next(ids),
        )["tools"]
        assert "include_shap_interactions" in json.dumps(definition["inputSchema"])

        def call(request):
            return call_mcp_tool(
                process, "chem_compute_call_tool",
                dict(server="ml-train", tool=tool, arguments=dict(project_root=str(tmp_path),
                     request=request)), next(ids),
            )["result"]

        trained = call(reg)
        assert trained["status"] == "ok", trained.get("message")
        fit = trained["receipt"]
        options.update(regression_receipt=fit, expected_regression_receipt_sha256=digest(fit),
                       expected_artifact_sha256=fit["artifact_sha256"])
        response = call(options)
        assert response["status"] == "ok", response.get("message")
        analysed = response["receipt"]
        assert analysed["fold_reports"][0]["tuning_replay"]["parameters"] == {
            key: values[0] for key, values in params[family].items()
        }
        for row in analysed["local"]:
            interaction = row["shap_interactions"]
            assert interaction["status"] == "checked", interaction
            assert abs(interaction["additivity_residual"]) <= row["additivity_tolerance"]
            assert row["portable_replay"]["max_component_difference"] <= row["additivity_tolerance"]


def test_training_background_skill_through_stdio(tmp_path, monkeypatch):
    pytest.importorskip("shap", exc_type=ImportError)
    from importlib.util import find_spec
    from itertools import count

    import jsonschema

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_regression_chain import matrix, training

    name = "ml_train_evaluate_predictions"
    example = skill_example("chem-ml-real-compute-runbook", name, case="tree-shap")
    example["project_root"] = str(tmp_path)
    base = dict(example["request"], regression=training(), local_sample_ids=["s0"],
                show_cache_status=True)
    options = dict(base, tree_shap_background="training_interventional")
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path),
               CHEM_COMPUTE_AUTHORITY_DB="", CHEM_COMPUTE_TASK_AUTHORITY_DSN="")
    with ExitStack() as stack:
        process = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(process.terminate)
        initialize_mcp(process)
        ids = count(2)
        assert "ml-train" in call_mcp_tool(
            process, "chem_compute_list_servers", {"compact": True}, next(ids)
        )["servers"]
        (definition,) = call_mcp_tool(
            process, "chem_compute_list_tools", dict(server="ml-train", tool=name, detail="full"),
            next(ids),
        )["tools"]

        def invoke(request):
            args = dict(example, request=request)
            jsonschema.validate(args, definition["inputSchema"])
            return call_mcp_tool(
                process, "chem_compute_call_tool",
                dict(server="ml-train", tool=name, arguments=args), next(ids),
            )

        started = perf_counter()
        path_dependent = invoke(base)["result"]["receipt"]
        path_seconds = perf_counter() - started
        started = perf_counter()
        first = invoke(options)
        interventional_seconds = perf_counter() - started
        assert first["result_status"] == "ok", first.get("result")
        report = first["result"]["receipt"]
        (row,) = report["local"]
        assert row["baseline_scope"] == "training_interventional" and row["unit"] == "eV"
        assert row["prediction"] == path_dependent["local"][0]["prediction"]
        assert abs(row["additivity_residual"]) <= row["additivity_tolerance"]
        assert not first["stage_response"]["scientific_qualification_passed"]
        # s0 is held out with Fe; the two Ni rows are the only background.
        membership = sorted(("s2", "s3"), key=lambda sample: digest([7, sample]))
        assert row["background"]["sample_ids_sha256"] == digest(membership)
        assert row["background"]["rows"] == row["background"]["groups"] == 2
        denied = invoke(dict(options, local_attribution="tree_path"))
        assert "interventional_background_requires_tree_shap" in denied["result"]["message"]
        fallback = invoke(dict(base, local_attribution="tree_path"))["result"]["receipt"]
        assert fallback["local"][0]["prediction"] == row["prediction"]
        pin = dict(options, expected_analysis_sha256=report["analysis_sha256"],
                   expected_page_sha256=report["page_sha256"], export_format="json")
        started = perf_counter()
        exported = invoke(pin)["result"]["receipt"]
        export_seconds = perf_counter() - started
        assert exported["cache_status"] == "hit"
        assert read_explanation_export(
            exported, expected_sha256=exported["export"]["sha256"],
            expected_page_sha256=report["page_sha256"],
        )["local"] == [row]
        print(
            f"TreeSHAP source stdio initial path={path_seconds:.4f}s "
            f"interventional after import={interventional_seconds:.4f}s "
            f"warm export={export_seconds:.4f}s"
        )

        # Reuse the registered training route and exercise native contributions
        # through feature_explanation_v1, including the portable replay worker.
        if find_spec("xgboost") is not None:
            regression = dict(options["regression"], model_family="xgboost")
            fit = invoke(regression)["result"]["receipt"]
            native = dict(
                base, regression=regression, regression_receipt=fit,
                scope="training", local_attribution="native_tree_shap", replay_model=True,
                expected_regression_receipt_sha256=digest(fit),
                expected_artifact_sha256=fit["artifact_sha256"],
            )
            blocked = invoke(dict(native, expected_artifact_sha256="a" * 64))
            assert "external_artifact_pin_mismatch" in blocked["result"]["message"]
            receipt = invoke(native)["result"]["receipt"]
            assert receipt["portable_replay"]["native_local_attributions_checked"] == 1
            (local,) = receipt["local"]
            assert local["method"] == "native_tree_shap"
            assert local["portable_replay"]["max_component_difference"] <= local["additivity_tolerance"]
            candidates = dict(
                feature_matrices=[matrix(20, 2, offset=20), matrix(80, 2)],
                pairs=[dict(left="s20", right="s21"), dict(left="s20", right="s80")],
                domain_policy="supported_only",
            )
            native_pool = dict(native, candidate_explanation=candidates)
            reply = invoke(native_pool)
            assert reply["result_status"] == "ok", reply["result"].get("message")
            pool = reply["result"]["receipt"]["portable_replay"]["candidates"]
            first, second, withheld, _ = pool["records"]
            assert first["method"] == second["method"] == "native_tree_shap"
            accepted_pair, blocked_pair = pool["pairs"]
            assert abs(accepted_pair["additivity_residual"]) <= accepted_pair["additivity_tolerance"]
            assert accepted_pair["prediction_delta"] == second["prediction"] - first["prediction"]
            assert withheld["explanation_status"] == blocked_pair["status"] == "withheld_descriptor_support"
            assert "contributions" not in withheld and "prediction_delta" not in blocked_pair
            assert pool["feature_columns"] == fit["artifact"]["features"]
            too_many = dict(
                native, candidate_explanation={"feature_matrices": [matrix(100, 33)]},
            )
            denied_pool = invoke(too_many)
            assert "native_replay_maximum_32_candidate_samples" in denied_pool["result"]["message"]


def test_chon_stdio_explanation_replay_pages_and_tampering(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from test_electronic_adsorption import inputs

    root = tmp_path / "project"
    root.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    server = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(root),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        },
    )
    request_id = 2

    def call(name, arguments):
        nonlocal request_id
        request_id += 1
        return call_mcp_tool(server, name, arguments, request_id)

    def invoke(route, tool, arguments):
        response = call(
            "chem_compute_call_tool", dict(server=route, tool=tool, arguments=arguments)
        )
        assert response["handler_executed"], response.get("error")
        return response["result"]

    def ml(request):
        return invoke(
            "ml-train",
            "ml_train_evaluate_predictions",
            dict(project_root=str(root), request=request),
        )

    try:
        initialize_mcp(server)
        servers = call("chem_compute_list_servers", {"compact": True})["servers"]
        assert {"electronic-post", "ml-train"} <= set(servers)
        catalog = call(
            "chem_compute_list_tools",
            dict(
                detail="full",
                selections={
                    "electronic-post": ["sumo_band_dos_render"],
                    "ml-train": ["ml_train_evaluate_predictions"],
                },
            ),
        )
        assert catalog["tool_count"] == 2
        assert any(
            t.get("local_batch") and t["name"] == "ml_train_evaluate_predictions"
            for t in catalog["tools"]
        )
        schema = next(
            tool["inputSchema"]
            for tool in catalog["tools"]
            if tool["name"] == "ml_train_evaluate_predictions"
        )
        request_schema = schema["properties"]["request"]["oneOf"]
        assert any("effect_limit" in entry.get("properties", {}) for entry in request_schema)

        for species in "CHON":
            folder = root / species
            folder.mkdir()
            data = invoke("electronic-post", "sumo_band_dos_render", inputs(folder, species))
            train = dict(
                operation="matrix_regression_v1",
                seed=7,
                trees=4,
                folds=2,
                export_model=True,
                **{key: data[key] for key in ("feature_matrix", "dataset", "adsorption_study")},
            )
            trained = ml(train)["receipt"]
            opts = dict(
                operation="feature_explanation_v1",
                scope="out_of_fold",
                regression=train,
                regression_receipt=trained,
                expected_regression_receipt_sha256=digest(trained),
                source_kind="synthetic",
                permutation_repeats=2,
                ablate=False,
                bootstrap_repeats=0,
                effect_limit=1,
                show_cache_status=True,
                comparison_holdouts=["element", "material_id", "parent_id"],
            )
            cold = ml(opts)["receipt"]
            assert cold["cache_status"] == "miss" and cold["effect_page"]["next_offset"] == 1
            assert cold["scope_evidence"]["reference_prediction_rows_checked"] == 4
            assert cold["holdout_comparisons"]["element"]["status"] == "blocked"
            assert cold["holdout_comparisons"]["material_id"]["status"] == "descriptive"
            assert cold["holdout_comparisons"]["material_id"]["fold_count"] == 4
            assert cold["holdout_comparisons"]["material_id"]["fold_reports"] == []
            warm = ml(
                dict(
                    opts,
                    detail_fold=0,
                    effect_offset=1,
                    expected_analysis_sha256=cold["analysis_sha256"],
                )
            )["receipt"]
            assert warm["cache_status"] == "hit"
            assert warm["analysis_sha256"] == cold["analysis_sha256"]
            if species == "C":
                args = dict(
                    server="ml-train",
                    tool="ml_train_evaluate_predictions",
                    arguments=dict(project_root=str(root)),
                    max_workers=2,
                )
                batch = [
                    {"id": str(i), "arguments": {"request": dict(opts, effect_offset=i)}}
                    for i in range(2)
                ]
                result = call("chem_compute_call_tool", dict(args, batch=batch))["result"]
                assert result["unsuccessful_ids"] == []
                assert [r["id"] for r in result["items"]] == ["0", "1"]
                assert all(
                    r["result"]["receipt"]["analysis_sha256"] == cold["analysis_sha256"]
                    for r in result["items"]
                )
                batch[1]["arguments"]["request"] = train
                denied = call("chem_compute_call_tool", dict(args, batch=batch))
                assert not denied["handler_executed"]
            assert warm["fold_reports"][0]["evaluation_ids"]
            comparison = ml(
                dict(
                    opts,
                    detail_holdout="material_id",
                    detail_fold=0,
                    expected_analysis_sha256=cold["analysis_sha256"],
                )
            )["receipt"]
            assert comparison["cache_status"] == "hit"
            (selected_fold,) = comparison["holdout_comparisons"]["material_id"]["fold_reports"]
            assert len(selected_fold["evaluation_ids"]) == 1
            assert comparison["holdout_comparisons"]["parent_id"]["fold_reports"] == []
            exported = ml(dict(opts, export_format="csv"))["receipt"]
            assert (
                exported["cache_status"] == "hit" and exported["export"]["media_type"] == "text/csv"
            )
            tampered = deepcopy(trained)
            tampered["matrix"]["matrix_sha256"] = "f" * 64
            refused = ml(
                dict(
                    opts,
                    regression_receipt=tampered,
                    expected_regression_receipt_sha256=digest(tampered),
                )
            )
            assert "reference_matrix_drift" in refused["message"]
            model = dict(
                opts,
                scope="training",
                comparison_holdouts=[],
                replay_model=True,
                expected_artifact_sha256=trained["artifact_sha256"],
                local_sample_ids=["1"],
            )
            local = ml(model)["receipt"]
            assert local["portable_replay"]["independently_pinned"]
            assert local["portable_replay"]["local_paths_checked"] == 1
            assert local["local"][0]["portable_replay"]["max_component_difference"] == 0
            assert (
                abs(local["local"][0]["additivity_residual"])
                <= local["local"][0]["additivity_tolerance"]
            )
            tampered = deepcopy(train)
            tampered["feature_matrix"]["values"][0][0] += 0.5
            assert "receipt" not in ml(dict(opts, regression=tampered))
            if species == "C":
                wrong_reference = deepcopy(train)
                wrong_reference["adsorption_study"]["ml_handoff"]["labels"][0]["reference"] = (
                    "false-reference"
                )
                assert (
                    "adsorption_evidence_mismatch"
                    in ml(dict(opts, regression=wrong_reference))["message"]
                )
                wrong_target = dict(
                    train,
                    target=dict(name="reaction_free_energy_ev", unit="eV/cell", source="thermal"),
                )
                assert (
                    "adsorption_target_mismatch"
                    in ml(dict(opts, regression=wrong_target))["message"]
                )
                alternate = root / "carbon-candidates"
                alternate.mkdir()
                candidate_args = inputs(alternate, species)
                for entry in candidate_args["dos_batch"]["samples"]:
                    path = alternate / entry["path"]
                    # Keep the DOS grid and structure, but use a distinct candidate XML and identity.
                    key = entry["id"]
                    xml = path.read_bytes().replace(
                        b"<incar/>", b"<incar><!-- candidate --></incar>"
                    )
                    if key == "2":
                        xml = xml.replace(b">Co<", b">Fe<").replace(b"PAW_PBE Co", b"PAW_PBE Fe")
                        poscar = alternate / entry["evidence"]["structure"]["path"]
                        poscar.write_text(poscar.read_text().replace("\nCo C\n", "\nFe C\n"))
                    path.write_bytes(xml)
                    entry["source_sha256"] = sha256(path.read_bytes()).hexdigest()
                    entry.update(id="candidate-" + key, task_id="candidate-task-" + key)
                    files = candidate_args["dataset"]["files"]
                    spec = files.pop(key)
                    spec["adsorption"]["parent_id"] = "candidate-parent-" + key
                    files[entry["id"]] = spec
                candidate_args["dataset"].pop("study")
                source = invoke("electronic-post", "sumo_band_dos_render", candidate_args)
                target_context = trained["artifact"]["label_context"]
                pair = dict(left="candidate-1", right="candidate-2")
                pair_input = dict(
                    feature_matrices=[source["feature_matrix"]],
                    datasets=[source["dataset"]],
                    pairs=[pair],
                    contexts={
                        sample: dict(
                            material_id="new-material-" + sample,
                            parent_id="candidate-parent-" + sample[-1],
                            composition="FeC",
                            species="C",
                            coverage_ml=0.25,
                            **target_context,
                        )
                        for sample in pair.values()
                    },
                )
                replayed = ml(dict(model, candidate_explanation=pair_input))["receipt"]
                candidate_pair = replayed["portable_replay"]["candidates"]["pairs"][0]
                assert (
                    candidate_pair["training_label_basis"]["basis"]
                    == "electronic_adsorption_energy"
                )
                assert candidate_pair["evidence"]["left"]["source"]["ordered_elements"] == ["C"]
                assert candidate_pair["identity"]["status"] == "different_source_linked_parents"
                assert (
                    abs(candidate_pair["additivity_residual"])
                    <= candidate_pair["additivity_tolerance"]
                )
                bad_species = deepcopy(pair_input)
                bad_species["contexts"][pair["left"]]["species"] = "H"
                assert ":species" in ml(dict(model, candidate_explanation=bad_species))["message"]
                bad_composition = deepcopy(pair_input)
                bad_composition["contexts"][pair["left"]]["composition"] = "Fe"
                assert (
                    ":composition"
                    in ml(dict(model, candidate_explanation=bad_composition))["message"]
                )
                bad_metadata = deepcopy(pair_input)
                bad_metadata["datasets"][0]["sample_metadata"][pair["left"]]["parent_id"] = (
                    "invented-parent"
                )
                assert (
                    "candidate_adsorption_metadata_mismatch"
                    in ml(dict(model, candidate_explanation=bad_metadata))["message"]
                )
                # Let the actual electronic producer bind both member records to the
                # same declared parent and substrate in its signed observations.
                tied_args = deepcopy(candidate_args)
                tied_input = deepcopy(pair_input)
                tied_input["pairs"][0]["require_shared_parent"] = True
                for sample in pair.values():
                    tied_args["dataset"]["files"][sample]["adsorption"].update(
                        parent_id="candidate-same-parent", substrate_id="candidate-same-substrate"
                    )
                    tied_input["contexts"][sample].update(
                        parent_id="candidate-same-parent", material_id="candidate-same-material"
                    )
                tied = invoke("electronic-post", "sumo_band_dos_render", tied_args)
                tied_input.update(feature_matrices=[tied["feature_matrix"]], datasets=[tied["dataset"]])
                tied_response = ml(dict(model, candidate_explanation=tied_input))
                assert tied_response["status"] == "ok", tied_response.get("message")
                tied_pair = tied_response["receipt"]["portable_replay"]["candidates"]["pairs"][0]
                assert tied_pair["identity"]["status"] == "source_linked_shared_parent"
                assert not tied_pair["identity"]["parent_structure_verified"]
                assert "shared_parent_unverified" not in tied_pair["comparability_reasons"]
                assert tied_pair["prediction_delta"] == candidate_pair["prediction_delta"]
    finally:
        server.terminate()
        server.wait(timeout=10)


def _replicated_metal_inputs(folder, species, inputs, xml):
    args = inputs(folder, species)
    dos = args["dos_batch"]
    config = args["dataset"]
    config["study"]["metal_site"] = "metal"
    dos["selections"].append(dict(site="metal", orbital="s", atoms=[1]))
    partial = '<set><set comment="spin 1"><r>-1 1</r><r>0 1</r><r>1 1</r></set></set>'
    projectors = f"<partial><array><field>energy</field><field>s</field><set>{partial * 2}</set></array></partial></dos>"
    for item in tuple(dos["samples"]):
        key = item["id"]
        base = config["files"][key]
        metal = base["energy"]["material_id"]
        for variant in (0, 1):
            sample_key = f"{key}-b" if variant else key
            parent = f"{metal}-b" if variant else metal
            # Each independent parent needs a distinct adsorbate site in both sources.
            position = "0.4" if variant else ".5"
            density = float(key) + 0.3 * variant
            adsorbed_energy = -12 - density
            clean_energy = -10 + 0.1 * variant

            def source(name, content):
                (folder / name).write_text(content)
                return dict(id=name, path=name, source_sha256=sha256(content.encode()).hexdigest())

            adsorbed = xml([metal, species], adsorbed_energy, density).replace("</dos>", projectors)
            if variant:
                adsorbed = adsorbed.replace("<v>.5 .5 .5</v>", f"<v>{position} .5 .5</v>")
            source_binding = source(sample_key + ".xml", adsorbed)
            pos_name = sample_key + ".pos"
            (folder / pos_name).write_text(
                f"fixture\n1\n4 0 0\n0 4 0\n0 0 4\n{metal} {species}\n1 1\nDirect\n0 0 0\n{position} .5 .5\n"
            )
            sample = dict(
                **source_binding,
                task_id="task" + sample_key,
                evidence={"structure": {"path": pos_name}},
            )
            sample["id"] = sample_key
            if variant:
                dos["samples"].append(sample)
                spec = config["files"][sample_key] = deepcopy(base)
                spec["adsorption"].update(parent_id=parent, substrate_id=parent)
                spec["energy"].update(
                    material_id=parent,
                    configuration_id="top" + sample_key,
                    rotation_group="rot" + sample_key,
                )
                spec["energy"]["clean"] = source(parent + ".xml", xml([metal], clean_energy, 1))
            else:
                item.update(sample)
    return args


def test_chon_ordered_batch_isolates_tampering_and_reuses_cold_pages(tmp_path, monkeypatch):
    from contextlib import ExitStack

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
    from test_electronic_adsorption import inputs, xml

    with ExitStack() as stack:
        server = stack.enter_context(
            start_mcp_server(
                "compute",
                env_overrides={
                    "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                    "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                },
            )
        )
        stack.callback(server.terminate)
        initialize_mcp(server)
        sequence = iter(range(3, 120))

        def call(name, args):
            return call_mcp_tool(server, name, args, next(sequence))

        def domain(route, tool, arguments):
            return call(
                "chem_compute_call_tool", dict(server=route, tool=tool, arguments=arguments)
            )["result"]

        assert "ml-train" in call("chem_compute_list_servers", {"compact": True})["servers"]
        discovery = call(
            "chem_compute_list_tools",
            dict(
                detail="full",
                selections={
                    "electronic-post": ["sumo_band_dos_render"],
                    "ml-train": ["ml_train_evaluate_predictions"],
                },
            ),
        )
        assert any(tool.get("local_batch") for tool in discovery["tools"])
        example = skill_example(
            "chem-ml-real-compute-runbook",
            "ml_train_evaluate_predictions",
            case="grouped-explanation",
        )
        assert example["request"]["operation"] == "feature_explanation_v1"
        options = {}
        for species in "CHON":
            root = tmp_path / species
            root.mkdir()
            parsed = domain(
                "electronic-post",
                "sumo_band_dos_render",
                _replicated_metal_inputs(root, species, inputs, xml),
            )
            handoff = parsed["adsorption_study"]["ml_handoff"]
            assert not handoff["blockers"], handoff
            observations = parsed["adsorption_study"]["observations"]
            assert len({row["structure_fingerprint"] for row in observations}) == 8
            assert set(handoff["independent_material_counts"].values()) == {2}
            training = dict(
                operation="matrix_regression_v1",
                seed=18,
                trees=4,
                export_model=True,
                **{
                    field: parsed[field]
                    for field in ("feature_matrix", "dataset", "adsorption_study")
                },
            )
            trained = domain(
                "ml-train",
                "ml_train_evaluate_predictions",
                dict(project_root=str(tmp_path), request=training),
            )
            assert "receipt" in trained, trained
            receipt = trained["receipt"]
            if species == "C":
                example["project_root"] = str(tmp_path)
                example["request"].update(
                    regression=training,
                    regression_receipt=receipt,
                    expected_regression_receipt_sha256=digest(receipt),
                )
                example_result = domain("ml-train", "ml_train_evaluate_predictions", example)
                example_receipt = example_result["receipt"]
                assert example_receipt["scope_evidence"]["reference_prediction_rows_checked"] == 8
                assert (
                    example_receipt["scope_evidence"]["scientific_qualification"] == "not_assessed"
                )
                assert len(example_receipt["effects"]) == 2
            options[species] = dict(
                operation="feature_explanation_v1",
                scope="out_of_fold",
                regression=training,
                regression_receipt=receipt,
                expected_regression_receipt_sha256=digest(receipt),
                source_kind="synthetic",
                local_sample_ids=["1"],
                comparison_holdouts=["element", "material_id"],
                negative_control_repeats=3,
                negative_control_donors="all_groups",
                evaluation_weights={"1": 2.0},
                permutation_repeats=11,
                permutation_donors="within_element",
                conditional_on=["dos.metal.s.unpolarized.center_ev"],
                joint_features=[
                    [
                        "dos.cell.total.unpolarized.states",
                        "dos.cell.total.unpolarized.near_fermi_states",
                    ]
                ],
                effect_limit=2,
                show_cache_status=True,
            )
        invalid = dict(options["C"], expected_regression_receipt_sha256="f" * 64)
        forged = deepcopy(options["C"]["regression_receipt"])
        artifact_pin = forged["artifact_sha256"]
        forged["artifact"]["trees"][0][0][4] += 0.2
        forged["artifact_sha256"] = digest(forged["artifact"])
        invalid_model = dict(
            options["C"],
            scope="training",
            replay_model=True,
            comparison_holdouts=[],
            negative_control_repeats=0,
            regression_receipt=forged,
            expected_regression_receipt_sha256=digest(forged),
            expected_artifact_sha256=artifact_pin,
        )
        duplicate = deepcopy(options["N"]["regression_receipt"]["request"])
        duplicate["rows"][1]["source_sha256"] = duplicate["rows"][0]["source_sha256"]
        invalid_duplicate = dict(
            options["N"],
            regression=duplicate,
            regression_receipt=None,
            expected_regression_receipt_sha256=None,
        )
        plan = [
            ("C", options["C"]),
            ("bad", invalid),
            ("H", options["H"]),
            ("bad-model", invalid_model),
            ("duplicate", invalid_duplicate),
            ("O", options["O"]),
            ("budget", dict(options["O"], max_work=1)),
            ("N", options["N"]),
            ("C-page", dict(options["C"], effect_offset=2)),
        ]
        args = dict(
            server="ml-train",
            tool="ml_train_evaluate_predictions",
            arguments=dict(project_root=str(tmp_path)),
            max_workers=4,
        )

        def batch(entries):
            return call(
                "chem_compute_call_tool",
                dict(
                    args,
                    batch=[dict(id=key, arguments={"request": value}) for key, value in entries],
                ),
            )

        envelope = batch(plan)
        assert envelope["result_status"] == "partial"
        reply = envelope["result"]
        assert reply["unsuccessful_ids"] == ["bad", "bad-model", "duplicate", "budget"]
        failures = {
            row["id"]: row["result"]["message"]
            for row in reply["items"]
            if row["id"] in reply["unsuccessful_ids"]
        }
        assert "external_artifact_pin_mismatch" in failures["bad-model"]
        assert "regression_receipt_digest_mismatch" in failures["bad"]
        assert "duplicate_source" in failures["duplicate"]
        assert "explanation_budget_exceeded" in failures["budget"]
        assert [row["id"] for row in reply["items"]] == [key for key, _ in plan]
        records = {
            row["id"]: row["result"]["receipt"]
            for row in reply["items"]
            if row["id"] not in failures
        }
        assert records["C"]["analysis_sha256"] == records["C-page"]["analysis_sha256"]
        assert records["C-page"]["cache_status"] in {"coalesced", "hit"}
        recovery = batch([("bad", options["C"]), ("budget", options["O"])])
        assert recovery["result_status"] == "ok"
        assert [row["id"] for row in recovery["result"]["items"]] == ["bad", "budget"]
        for restored, original in zip(
            recovery["result"]["items"], (records["C"], records["O"]), strict=True
        ):
            assert restored["result"]["receipt"]["page_sha256"] == original["page_sha256"]
            assert restored["result"]["receipt"]["cache_status"] == "hit"
        for species in "CHON":
            row = records[species]
            assert row["scope_evidence"]["reference_prediction_rows_checked"] == 8
            assert row["negative_control"]["covered_fits"] == 4
            assert all(
                fold["negative_control"]["donors"] == "all_groups" for fold in row["fold_reports"]
            )
            assert row["holdout_comparisons"]["element"]["fold_count"] == 4
            assert row["holdout_comparisons"]["material_id"]["fold_count"] == 8
            assert row["local"][0]["holdout_stability"]["material_id"]["status"] == "compared"
            assert all(fold["exchange"]["distinct_orders"] == 1 for fold in row["fold_reports"])
            assert all(
                fold["conditional_exchange"]["distinct_orders"] == 1 for fold in row["fold_reports"]
            )
        warm = batch(
            [
                (
                    species,
                    dict(
                        options[species],
                        export_format="json",
                        expected_analysis_sha256=records[species]["analysis_sha256"],
                        expected_page_sha256=records[species]["page_sha256"],
                    ),
                )
                for species in "CHON"
            ]
        )
        assert warm["result_status"] == "ok"
        assert all(
            row["result"]["receipt"]["cache_status"] == "hit" for row in warm["result"]["items"]
        )
        for row in warm["result"]["items"]:
            receipt = row["result"]["receipt"]
            imported = read_explanation_export(
                receipt,
                expected_sha256=receipt["export"]["sha256"],
                expected_page_sha256=records[row["id"]]["page_sha256"],
            )
            assert imported["analysis_sha256"] == records[row["id"]]["analysis_sha256"]


def test_multibatch_candidate_skill_example_and_restart(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    from test_regression_chain import matrix, training

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import (
        call_mcp_tool,
        initialize_mcp,
        mcp_notification,
        skill_example,
        start_mcp_server,
    )

    example = skill_example(
        "chem-ml-real-compute-runbook",
        "ml_train_evaluate_predictions",
        case="candidate-explanation",
    )
    regression = training()
    regression["feature_matrix"] = matrix(0, 4)
    regression["additional_batches"] = [
        dict(feature_matrix=matrix(4, 5), labels=regression["labels"][4:])
    ]
    regression["labels"] = regression["labels"][:4]
    candidates = [matrix(10, 2), matrix(50, 2)]
    env = dict(CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path))

    def server_call(stack):
        server = stack.enter_context(start_mcp_server("compute", env_overrides=env))
        stack.callback(server.terminate)
        initialize_mcp(server)
        ids = iter(range(3, 100))

        def call(tool, arguments):
            return call_mcp_tool(server, tool, arguments, next(ids))

        assert "ml-train" in call("chem_compute_list_servers", {"compact": True})["servers"]
        discovered = call(
            "chem_compute_list_tools",
            dict(server="ml-train", tool="ml_train_evaluate_predictions", detail="full"),
        )
        assert discovered["tools"][0]["local_batch"]
        assert "candidate_explanation" in str(discovered["tools"][0]["inputSchema"])
        return server, call

    def ml(call, request):
        return call(
            "chem_compute_call_tool",
            dict(
                server="ml-train",
                tool="ml_train_evaluate_predictions",
                arguments=dict(project_root=str(tmp_path), request=request),
            ),
        )

    with ExitStack() as stack:
        server, call = server_call(stack)
        trained = ml(call, regression)["result"]["receipt"]
        assert len(trained["matrix"]["batch_hashes"]) == 2
        request = example["request"]
        assert request["operation"] == "feature_explanation_v1"
        pair_options = request["candidate_explanation"]
        assert len(pair_options["pairs"]) == 1
        pair_options.update(
            feature_matrices=candidates,
            pairs=[dict(left="s10", right="s50")],
            contexts={
                sample: dict(
                    material_id="material-" + sample,
                    parent_id="parent-" + sample,
                    composition="FeO",
                    species="O",
                    coverage_ml=coverage,
                    reference="clean+O",
                    settings_hash="pbe-450",
                )
                for sample, coverage in (("s10", 0.25), ("s50", 0.5))
            },
            ratios=[
                dict(
                    numerator=trained["artifact"]["features"][0]["name"],
                    denominator=trained["artifact"]["features"][1]["name"],
                    minimum_abs_denominator=0.01,
                )
            ],
        )
        request.update(
            regression=regression,
            regression_receipt=trained,
            expected_regression_receipt_sha256=digest(trained),
            expected_artifact_sha256=trained["artifact_sha256"],
            show_cache_status=True,
        )
        outcome = ml(call, request)
        assert outcome["result_status"] == "ok", outcome["result"].get("message")
        first = outcome["result"]["receipt"]
        candidates_report = first["portable_replay"]["candidates"]
        assert candidates_report["scope"] == "unlabelled_candidate_prediction"
        (pair,) = candidates_report["pairs"]
        assert pair["unit"] == "eV" and pair["status"] == "model_only_incomparable"
        assert "heterogeneous_coverage_ml" in pair["comparability_reasons"]
        assert "descriptor_support_incomplete" in pair["comparability_reasons"]
        assert pair["descriptor_ratios"][0]["left"]["reason"] == "denominator_below_limit"
        assert abs(pair["additivity_residual"]) <= pair["additivity_tolerance"]
        strict_request = dict(
            request, candidate_explanation=dict(pair_options, domain_policy="supported_only")
        )
        strict = ml(call, strict_request)["result"]["receipt"]["portable_replay"]["candidates"]
        assert strict["feature_columns"] == trained["artifact"]["features"]
        assert strict["input_links_sha256"] == candidates_report["input_links_sha256"]
        assert all(
            row["explanation_status"] == "withheld_descriptor_support"
            and "prediction" not in row and "contributions" not in row
            for row in strict["records"]
        )
        assert strict["pairs"][0]["status"] == "withheld_descriptor_support"
        assert "prediction_delta" not in strict["pairs"][0]
        assert strict["pairs"][0]["evidence"] == pair["evidence"]
        strict_receipt = ml(call, strict_request)["result"]["receipt"]
        strict_export = ml(call, dict(
            strict_request, export_format="json",
            expected_analysis_sha256=strict_receipt["analysis_sha256"],
            expected_page_sha256=strict_receipt["page_sha256"],
        ))["result"]["receipt"]
        exported = read_explanation_export(
            strict_export, expected_sha256=strict_export["export"]["sha256"],
            expected_page_sha256=strict_receipt["page_sha256"],
        )
        assert exported["portable_replay"]["candidates"] == strict
        predicted = ml(
            call,
            dict(
                operation="predict_grouped_v1",
                feature_matrices=candidates,
                artifact=trained["artifact"],
                expected_sha256=trained["artifact_sha256"],
                expected_dataset_sha256=trained["dataset_version"]["sha256"],
            ),
        )["result"]["receipt"]
        assert candidates_report["input_links_sha256"] == predicted["input_links_sha256"]
        for candidate, expected in zip(
            candidates_report["records"], predicted["predictions"], strict=True
        ):
            assert candidate["sample_id"] == expected["sample_id"]
            assert candidate["prediction"] == expected["prediction"]
            assert candidate["unit"] == "eV" and candidate["domain"]["status"] == "outside"
            assert candidate["prediction_interval"] == dict(
                status="descriptor_support_incomplete", lower=None, upper=None,
            )
            assert candidate["label_evidence"] == "unavailable"
            assert abs(candidate["additivity_residual"]) <= candidate["additivity_tolerance"]
        supported = matrix(70, 2, offset=70)
        candidate_context = pair_options["contexts"]["s10"]
        support_request = dict(
            feature_matrices=[supported],
            contexts={
                "s70": dict(candidate_context, material_id="material-s70", parent_id="parent-s70"),
                "s71": dict(candidate_context, material_id="material-s71", parent_id="parent-s71",
                            settings_hash="unmatched"),
            },
        )
        inside = ml(call, dict(request, candidate_explanation=support_request))[
            "result"
        ]["receipt"]["portable_replay"]["candidates"]["records"]
        assert all(candidate["domain"]["status"] == "inside" for candidate in inside)
        assert inside[0]["prediction_interval"]["status"] == "empirical"
        assert inside[0]["prediction_interval"]["lower"] < inside[0]["prediction"]
        assert inside[1]["prediction_interval"] == dict(
            status="candidate_calibration_reference_unverified", lower=None, upper=None,
        )
        guarded_request = dict(
            request, candidate_explanation=dict(support_request, domain_policy="supported_only")
        )
        guarded = ml(call, guarded_request)["result"]["receipt"]["portable_replay"]["candidates"]
        assert guarded["records"] == inside
        thermal_regression = dict(regression, target=dict(
            regression["target"], name="reaction_free_energy_ev",
        ))
        thermal_receipt = ml(call, thermal_regression)["result"]["receipt"]
        assert thermal_receipt["artifact"]["calibration"]["status"] == "empirical"
        thermal = ml(call, dict(
            request, regression=thermal_regression, regression_receipt=thermal_receipt,
            expected_regression_receipt_sha256=digest(thermal_receipt),
            expected_artifact_sha256=thermal_receipt["artifact_sha256"],
            candidate_explanation=support_request,
        ))["result"]["receipt"]["portable_replay"]["candidates"]["records"]
        assert thermal[0]["prediction_interval"] == dict(
            status="training_thermal_reference_unverified", lower=None, upper=None,
        )
        bad_label = deepcopy(regression)
        bad_label["additional_batches"][0]["labels"][-1]["label"] += 0.01
        bad_columns = deepcopy(candidates)
        bad_columns[0]["columns"].reverse()
        missing_columns = deepcopy(candidates)
        missing_columns[0]["columns"].pop()
        duplicate = dict(
            request, candidate_explanation=dict(feature_matrices=[regression["feature_matrix"]])
        )
        rotated_alias = deepcopy(request)
        rotated_alias["candidate_explanation"]["contexts"]["s10"]["rotation_group"] = (
            trained["artifact"]["seen"]["rotation_group"][0]
        )
        contaminated = deepcopy(regression)
        contaminated["additional_batches"][0]["labels"][-1]["parent_id"] = regression["labels"][0][
            "parent_id"
        ]
        forged = deepcopy(trained)
        forged["dataset_version"]["sha256"] = "8" * 64
        for tampered, diagnostic in (
            (dict(request, regression=bad_label), "reference_request_drift"),
            (dict(request, candidate_explanation=dict(feature_matrices=bad_columns)), ""),
            (dict(request, candidate_explanation=dict(feature_matrices=missing_columns)), ""),
            (duplicate, "candidate_overlaps_regression_evidence"),
            (rotated_alias, "candidate_overlaps_regression_evidence"),
            (dict(request, regression=contaminated), ""),
            (
                dict(
                    request,
                    regression_receipt=forged,
                    expected_regression_receipt_sha256=digest(forged),
                ),
                "reference_dataset_version_drift",
            ),
        ):
            failure = ml(call, tampered)
            assert failure["result_status"] != "ok" and "receipt" not in (failure["result"] or {})
            if diagnostic:
                assert diagnostic in failure["result"]["message"]
        pending = dict(
            request,
            export_format="json",
            expected_analysis_sha256=first["analysis_sha256"],
            expected_page_sha256=first["page_sha256"],
        )
        mcp_notification(
            server,
            dict(
                jsonrpc="2.0",
                id=500,
                method="tools/call",
                params=dict(
                    name="chem_compute_call_tool",
                    arguments=dict(
                        server="ml-train",
                        tool="ml_train_evaluate_predictions",
                        arguments=dict(project_root=str(tmp_path), request=pending),
                    ),
                ),
            ),
        )

    with ExitStack() as stack:
        _, call = server_call(stack)
        retried = ml(
            call,
            dict(
                request,
                export_format="json",
                expected_analysis_sha256=first["analysis_sha256"],
                expected_page_sha256=first["page_sha256"],
            ),
        )["result"]["receipt"]
        assert retried["cache_status"] == "miss"
        page = read_explanation_export(
            retried,
            expected_sha256=retried["export"]["sha256"],
            expected_page_sha256=first["page_sha256"],
        )
        assert page["portable_replay"]["candidates"] == candidates_report


def test_candidate_ranking_recomputes_top_k_and_reports_no_signal(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server

    features = [
        dict(name=name, unit="1", source="analytic") for name in ("signal", "copy", "constant")
    ]
    rows = [
        dict(
            sample_id=f"train-{i}",
            material_id=f"train-{i}",
            parent_id=f"parent-{i}",
            values=[float(i), float(i), 1.0],
            label=1.0 + i * 2,
            reference="model-ref",
            settings_hash="model-settings",
        )
        for i in range(14)
    ]
    regression = dict(
        operation="grouped_regression_v1",
        rows=rows,
        features=features,
        target=dict(name="energy", unit="eV", source="analytic"),
        trees=8,
        seed=31,
        folds=2,
        export_model=True,
    )
    candidates = [dict(sample_id=f"c{i}", values=[float(i), float(i), 1.0]) for i in range(1, 9)]
    contexts = {
        row["sample_id"]: dict(
            material_id="m-" + row["sample_id"],
            parent_id="p-" + row["sample_id"],
            composition="FeO" if row["sample_id"] != "c8" else "OFe",
            species="O",
            coverage_ml=0.25,
            reference="model-ref",
            settings_hash="model-settings",
        )
        for row in candidates
    }
    with ExitStack() as stack:
        server = stack.enter_context(
            start_mcp_server(
                "compute",
                env_overrides={
                    "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                    "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                },
            )
        )
        stack.callback(server.terminate)
        initialize_mcp(server)
        seq = iter(range(3, 20))

        def call(tool, arguments):
            return call_mcp_tool(server, tool, arguments, next(seq))

        assert "ml-train" in call("chem_compute_list_servers", {"compact": True})["servers"]
        schema = call(
            "chem_compute_list_tools",
            dict(server="ml-train", tool="ml_train_evaluate_predictions", detail="full"),
        )
        assert schema["tools"][0]["local_batch"]
        assert "feature_families" in str(schema["tools"][0]["inputSchema"])
        common = dict(
            server="ml-train",
            tool="ml_train_evaluate_predictions",
            arguments=dict(project_root=str(tmp_path)),
        )
        trained_args = dict(common, arguments=dict(common["arguments"], request=regression))
        trained = call("chem_compute_call_tool", trained_args)["result"]["receipt"]
        example = skill_example(
            "chem-ml-real-compute-runbook",
            "ml_train_evaluate_predictions",
            case="candidate-ranking",
        )
        base = example["request"]
        documented_ranking = base.pop("candidate_explanation")["ranking"]
        base.update(
            regression=regression,
            regression_receipt=trained,
            expected_artifact_sha256=trained["artifact_sha256"],
            expected_regression_receipt_sha256=digest(trained),
            candidate_limit=3,
        )

        def item(id_, removed):
            return dict(
                id=id_,
                arguments={
                    "request": dict(
                        base,
                        candidate_explanation=dict(
                            candidates=candidates,
                            contexts=contexts,
                            pairs=[dict(left="c1", right="c8")],
                            ranking=dict(
                                k=documented_ranking["k"],
                                degeneracy=documented_ranking["degeneracy"],
                                direction=documented_ranking["direction"],
                                **removed,
                            ),
                        ),
                    )
                },
            )

        response = call(
            "chem_compute_call_tool",
            dict(
                common,
                max_workers=2,
                batch=[
                    item(
                        "families",
                        {"feature_families": {"joint": ["signal", "copy"], "null": ["constant"]}},
                    ),
                    item("constant", {"removed_features": ["constant"]}),
                    item("unknown", {"feature_families": {"bad": ["missing"]}}),
                ],
            ),
        )
        assert response["result_status"] == "partial"
        assert response["result"]["unsuccessful_ids"] == ["unknown"]
        signal, constant = [
            row["result"]["receipt"]["portable_replay"]["candidates"]
            for row in response["result"]["items"][:2]
        ]
        pair = signal["pairs"][0]
        assert pair["status"] == "prediction_contrast" and pair["prediction_delta"] > 0
        assert pair["prediction_delta"] == pytest.approx(sum(pair["contributions"].values()))
        ranking = signal["ranking"]["feature_families"]["joint"]
        cohort = ranking["cohorts"][0]
        assert cohort["top_k_before"] == cohort["top_k_after"] == ["c1"]
        assert cohort["near_degenerate_before"] == ["c1"]
        assert cohort["near_degenerate_after"] == [f"c{i}" for i in range(1, 9)]
        assert ranking["material_membership_change"]["fraction_changed"] == pytest.approx(7 / 8)
        assert ranking["material_top_k_membership_change"]["fraction_changed"] == 0
        assert cohort["boundary_tied_after"]
        assert cohort["near_degenerate_groups_after"] == [
            dict(
                first_rank=1,
                last_rank=8,
                sample_ids=[f"c{i}" for i in range(1, 9)],
                span=0,
            )
        ]
        assert (
            ranking["material_membership_change"]["interval"]["status"]
            == "descriptive_resampling_range"
        )
        assert constant["ranking"]["material_membership_change"]["fraction_changed"] == 0
        assert cohort["boundary_after"]["status"] == "within_degeneracy_tolerance"
        assert cohort["boundary_after"]["near_boundary_count"] == 8
        assert signal["ranking"]["feature_families"]["null"] == constant["ranking"]
        assert signal["page"]["next_offset"] == 3
        recovery = call(
            "chem_compute_call_tool",
            dict(
                common,
                batch=[item("unknown", {"removed_features": ["constant"]})],
            ),
        )
        assert recovery["result_status"] == "ok"
        assert (
            recovery["result"]["items"][0]["result"]["receipt"]["portable_replay"]["candidates"]
            == constant
        )
        thermal = dict(
            regression,
            target=dict(name="reaction_free_energy_ev", unit="eV", source="declared corrections"),
        )
        thermal_fit = call(
            "chem_compute_call_tool",
            dict(
                common,
                arguments=dict(common["arguments"], request=thermal),
            ),
        )["result"]["receipt"]
        thermal_request = item("thermal", {"removed_features": ["constant"]})["arguments"][
            "request"
        ]
        thermal_request.update(
            regression=thermal,
            regression_receipt=thermal_fit,
            expected_artifact_sha256=thermal_fit["artifact_sha256"],
            expected_regression_receipt_sha256=digest(thermal_fit),
        )
        model_only = call(
            "chem_compute_call_tool",
            dict(
                common,
                arguments=dict(
                    common["arguments"],
                    request=thermal_request,
                ),
            ),
        )["result"]["receipt"]["portable_replay"]["candidates"]
        assert model_only["pairs"][0]["status"] == "model_only_incomparable"
        assert model_only["pairs"][0]["comparability_reasons"] == [
            "training_thermal_reference_unverified"
        ]
        assert model_only["ranking"]["cohorts"][0]["status"] == "blocked"


def test_thousand_candidate_stdio_pages_and_cross_process_retry(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    names = ["signal", *(f"constant_{i}" for i in range(31))]
    regression = dict(
        operation="grouped_regression_v1",
        seed=17,
        trees=4,
        folds=2,
        select_k=1,
        export_model=True,
        features=[dict(name=name, unit="1", source="constructed") for name in names],
        target=dict(name="energy", unit="eV", source="constructed"),
        rows=[
            dict(
                sample_id=f"t{i}",
                material_id=f"m{i}",
                parent_id=f"p{i}",
                values=[float(i), *([1.0] * 31)],
                label=float(i * i),
                reference="test-reference",
                settings_hash="test-settings",
            )
            for i in range(12)
        ],
    )
    candidates = [
        dict(sample_id=f"c{i:04}", values=[float(i % 10 + 1), *([1.0] * 31)]) for i in range(1000)
    ]
    contexts = {
        row["sample_id"]: dict(
            material_id=f"candidate-material-{i // 20}",
            parent_id=f"candidate-parent-{i // 20}",
            composition="FeO",
            coverage_ml=0.25,
            species="O",
            reference="test-reference",
            settings_hash="test-settings",
        )
        for i, row in enumerate(candidates)
    }

    with ExitStack() as stack:

        def start():
            environment = dict(
                CHEM_COMPUTE_PROJECT_ROOT=str(tmp_path), CHEM_COMPUTE_EVIDENCE_ROOT=str(tmp_path)
            )
            server = stack.enter_context(start_mcp_server("compute", env_overrides=environment))
            stack.callback(server.terminate)
            initialize_mcp(server)
            assert (
                "ml-train"
                in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 3)[
                    "servers"
                ]
            )
            catalog = call_mcp_tool(
                server,
                "chem_compute_list_tools",
                dict(server="ml-train", tool="ml_train_evaluate_predictions", detail="full"),
                4,
            )
            assert catalog["tools"][0]["local_batch"]
            sequence = iter(range(5, 100))

            def call(request=None, *, items=None):
                args = dict(project_root=str(tmp_path))
                outer = dict(
                    server="ml-train", tool="ml_train_evaluate_predictions", arguments=args
                )
                if items is not None:
                    outer.update(
                        max_workers=2,
                        batch=[dict(id=key, arguments={"request": item}) for key, item in items],
                    )
                else:
                    args["request"] = request
                return call_mcp_tool(server, "chem_compute_call_tool", outer, next(sequence))

            return server, call

        server, call = start()
        trained = call(regression)["result"]["receipt"]
        request = dict(
            operation="feature_explanation_v1",
            scope="training",
            replay_model=True,
            regression=regression,
            regression_receipt=trained,
            expected_artifact_sha256=trained["artifact_sha256"],
            expected_regression_receipt_sha256=digest(trained),
            ablate=False,
            permutation_repeats=0,
            bootstrap_repeats=0,
            show_cache_status=True,
            candidate_explanation=dict(candidates=candidates, contexts=contexts),
        )

        def receipt(reply):
            assert reply["result_status"] == "ok", reply.get("result")
            return reply["result"]["receipt"]

        start_time = perf_counter()
        first = receipt(call(request))
        cold = perf_counter() - start_time
        assert first["cache_status"] == "miss"
        pin = dict(request, expected_analysis_sha256=first["analysis_sha256"])
        start_time = perf_counter()
        warm = receipt(call(pin))
        hot = perf_counter() - start_time
        assert warm["cache_status"] == "hit" and warm["page_sha256"] == first["page_sha256"]
        original = first["portable_replay"]["candidates"]
        assert original["page"] == dict(total=1000, offset=0, returned=32, next_offset=32)
        records = []
        for offset in range(0, 1000, 128):
            page = receipt(call(dict(pin, candidate_offset=offset, candidate_limit=128)))
            part = page["portable_replay"]["candidates"]
            assert part["records_sha256"] == original["records_sha256"]
            records.extend(part["records"])
        assert digest(records) == original["records_sha256"]
        assert [row["sample_id"] for row in records] == [row["sample_id"] for row in candidates]
        assert all(
            abs(row["additivity_residual"]) <= row["additivity_tolerance"] for row in records
        )
        failing = dict(pin, expected_page_sha256="f" * 64)
        batch = call(items=[("failed", failing), ("page", dict(pin, candidate_offset=32))])
        assert batch["result_status"] == "partial" and batch["result"]["unsuccessful_ids"] == [
            "failed"
        ]
        assert (
            "explanation_page_digest_mismatch" in batch["result"]["items"][0]["result"]["message"]
        )
        export_request = dict(pin, expected_page_sha256=first["page_sha256"], export_format="json")
        other_server, other = start()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(sender, export_request) for sender in (call, other)]
            exports = [receipt(future.result()) for future in futures]
        assert [item["cache_status"] for item in exports] == ["hit", "miss"]
        assert exports[0]["export"] == exports[1]["export"]
        exported = read_explanation_export(
            exports[1],
            expected_sha256=exports[0]["export"]["sha256"],
            expected_page_sha256=first["page_sha256"],
        )
        assert exported["portable_replay"]["candidates"] == original
        truncated = deepcopy(exports[1])
        truncated["export"]["content"] = truncated["export"]["content"][:-1]
        with pytest.raises(ValueError, match="explanation_export_digest_mismatch"):
            read_explanation_export(
                truncated,
                expected_sha256=exports[0]["export"]["sha256"],
                expected_page_sha256=first["page_sha256"],
            )
        changed = deepcopy(pin)
        changed["candidate_explanation"]["candidates"][-1]["values"][0] = 2.5
        assert "explanation_analysis_digest_mismatch" in other(changed)["result"]["message"]
        # Measure the changed input cold in the original process.
        changed.pop("expected_analysis_sha256")
        start_time = perf_counter()
        modified = receipt(call(dict(changed, candidate_offset=999)))
        edited = perf_counter() - start_time
        mod_record = modified["portable_replay"]["candidates"]["records"][0]
        assert mod_record["feature_vector_sha256"] != records[-1]["feature_vector_sha256"]
        assert modified["analysis_sha256"] != first["analysis_sha256"]
        changed["candidate_explanation"]["candidates"].reverse()
        reordered = receipt(other(changed))
        assert reordered["portable_replay"]["candidates"]["records"][0] == mod_record
        ranking_request = dict(
            request,
            candidate_explanation=dict(
                request["candidate_explanation"],
                ranking=dict(
                    feature_families={"signal": ["signal"], "null": ["constant_0"]},
                    k=20,
                    degeneracy=0.01,
                ),
            ),
        )
        start_time = perf_counter()
        ranked = receipt(call(ranking_request))
        ranking_time = perf_counter() - start_time
        ranked_candidates = ranked["portable_replay"]["candidates"]
        assert ranked_candidates["records_sha256"] == original["records_sha256"]
        for family in ranked_candidates["ranking"]["feature_families"].values():
            (cohort,) = family["cohorts"]
            assert cohort["count"] == 1000 and len(cohort["top_k_after"]) == 20
        ranking_families = ranked_candidates["ranking"]["feature_families"]
        assert ranking_families["signal"]["scoring"]["fit_executed"]
        assert ranking_families["null"]["scoring"] == {
            "fit_executed": False, "eligible_candidates": 1000,
        }
        assert ranking_families["null"]["material_membership_change"]["fraction_changed"] == 0
        ranked_detail = receipt(call(dict(
            ranking_request, include_ranking_boundary_members=True,
            expected_analysis_sha256=ranked["analysis_sha256"],
        )))
        assert ranked_detail["cache_status"] == "hit"
        detailed = ranked_detail["portable_replay"]["candidates"]["ranking"]["feature_families"]
        edge = detailed["signal"]["cohorts"][0]["boundary_after"]
        assert edge["near_boundary"] == [row["sample_id"] for row in candidates]
        assert ranking_families["signal"]["cohorts"][0]["boundary_after"] == {
            name: value for name, value in edge.items() if name != "near_boundary"
        }
        assert ranked_detail["page_sha256"] != ranked["page_sha256"]
        ranked_next = receipt(
            call(
                dict(
                    ranking_request,
                    candidate_offset=32,
                    expected_analysis_sha256=ranked["analysis_sha256"],
                )
            )
        )
        assert ranked_next["cache_status"] == "hit"
        for process in (server, other_server):
            process.terminate()
            process.wait(timeout=10)
        print(
            f"1000 candidates, cold={cold:.4f}s warm={hot:.4f}s edited={edited:.4f}s "
            f"two families={ranking_time:.4f}s default={len(json.dumps(first).encode())} B "
            f"ranked={len(json.dumps(ranked).encode())} B "
            f"ranked with boundary IDs={len(json.dumps(ranked_detail).encode())} B "
            f"export={len(exports[0]['export']['content'].encode())} B"
        )


def test_saved_grouped_explanation_after_migration(tmp_path):
    from packages.chem_compute_ml.tests.test_grouped_csv_mcp import _save, _write
    from packages.chem_compute_ml.tests.test_portable_reopen_mcp import _server

    old, new = tmp_path / "source", tmp_path / "moved"
    old.mkdir()
    new.mkdir()
    train = dict(
        operation="grouped_regression_v1", seed=43, trees=7, folds=3, export_model=True, coverage=.75,
        target=dict(name="modulus", unit="GPa", source="synthetic"),
        features=[dict(name="porosity", unit="1", source="synthetic"),
                  dict(name="density", unit="g/cm3", source="synthetic")],
        rows=dict(csv_path=str(old / "observations.csv")),
    )
    rows = []
    for i in range(24):
        key, x = f"p{i}", 1 + (i % 11) * .11
        rows.append(dict(
            sample_id=key, task_id="job" + key, material_id=key, parent_id=key, rotation_group=key,
            element="Si", species="C", split="train" if i < 12 else "calibration" if i < 18 else "test",
            porosity=(i % 4) * .05, porosity_unit="1", density=x, density_unit="g/cm3",
            modulus=120*x - i % 4 + i*.2, modulus_unit="GPa",
        ))
    _write(train, rows)
    with _server(old) as ml:
        fit = ml(train)
        model = fit["receipt"]
        inline = dict(
            operation="feature_explanation_v1", regression=model["request"], regression_receipt=model,
            expected_regression_receipt_sha256=digest(model), scope="independent_test", show_cache_status=True,
            expected_artifact_sha256=model["artifact_sha256"], replay_model=True, source_kind="synthetic",
            permutation_repeats=3, bootstrap_repeats=0, ablate=False, local_sample_ids=["p20"],
            joint_features=[["density", "porosity"]],
        )
        expected = ml(inline)["receipt"]
    path = new / "saved.json"
    query = dict(inline, regression=_save(path, fit))
    del query["regression_receipt"]
    assert len(json.dumps(query)) * 10 < len(json.dumps(inline))
    with _server(new) as ml:
        fresh = ml(query)
        assert fresh["training_executed"] and fresh["receipt"] == expected
        report = fresh["receipt"]
        assert report["scope_evidence"]["reference_prediction_rows_checked"] == 6
        point, = report["local"]
        assert point["sample_id"] == "p20" and point["unit"] == "GPa"
        assert set(point["contributions"]) == {"density", "porosity"}
        actual = next(r["prediction"] for r in model["calibration"]["tests"] if r["sample_id"] == "p20")
        assert point["baseline"] + sum(point["contributions"].values()) == pytest.approx(actual)
        download = dict(query, export_format="csv", expected_analysis_sha256=report["analysis_sha256"])
        warm = ml(download)
        assert not warm["training_executed"] and warm["receipt"]["cache_status"] == "hit"
        table = read_explanation_export(
            warm["receipt"], expected_sha256=warm["receipt"]["export"]["sha256"],
            expected_page_sha256=report["page_sha256"],
        )
        assert {r["unit"] for r in table} == {"GPa"}
        assert {r["target"] for r in table} == {"modulus"}
        assert {r["regression_request_sha256"] for r in table} == {model["request_sha256"]}
        assert any(len(effect["features"]) == 2 for effect in report["effects"])
        units = {"density": "g/cm3", "porosity": "1"}
        for effect, row in zip(report["effects"], table, strict=True):
            assert json.loads(row["feature_units_json"]) == [units[name] for name in effect["features"]]
            assert json.loads(row["features_json"]) == effect["features"]
            assert float(row["delta_group_mae"]) == effect["delta_group_mae"]
        assert "conflicting_regression_receipt" in ml(dict(query, regression_receipt=model))["message"]
        assert "regression_receipt_digest_mismatch" in ml(dict(query, expected_regression_receipt_sha256="0"*64))["message"]
        path.write_text("{}")
        assert "saved_regression_file_digest_mismatch" in ml(download)["message"]
