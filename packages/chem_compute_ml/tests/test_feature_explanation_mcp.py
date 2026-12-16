"""Source stdio validation from the CHON producer to explanation readback."""

from copy import deepcopy
from pathlib import Path

from chem_compute_ml.matrix_regression import digest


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
        assert any(t.get("local_batch") and t["name"] == "ml_train_evaluate_predictions"
                   for t in catalog["tools"])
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
                args = dict(server="ml-train", tool="ml_train_evaluate_predictions",
                            arguments=dict(project_root=str(root)), max_workers=2)
                batch = [{"id": str(i), "arguments": {"request": dict(opts, effect_offset=i)}}
                         for i in range(2)]
                result = call("chem_compute_call_tool", dict(args, batch=batch))["result"]
                assert result["unsuccessful_ids"] == []
                assert [r["id"] for r in result["items"]] == ["0", "1"]
                assert all(r["result"]["receipt"]["analysis_sha256"] == cold["analysis_sha256"]
                           for r in result["items"])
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
            assert (
                abs(local["local"][0]["additivity_residual"])
                <= local["local"][0]["additivity_tolerance"]
            )
            tampered = deepcopy(train)
            tampered["feature_matrix"]["values"][0][0] += 0.5
            assert "receipt" not in ml(dict(opts, regression=tampered))
    finally:
        server.terminate()
        server.wait(timeout=10)
