"""Source stdio validation from the CHON producer to explanation readback."""

from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from chem_compute_ml.feature_explanation_output import read_explanation_export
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
            token = f"0.{4 + variant}"
            density = float(key) + 0.3 * variant
            adsorbed_energy = -12 - density
            clean_energy = -10 + 0.1 * variant

            def source(name, content):
                (folder / name).write_text(content)
                return dict(id=name, path=name, source_sha256=sha256(content.encode()).hexdigest())

            adsorbed = xml([metal, species], adsorbed_energy, density).replace("</dos>", projectors)
            if variant:
                adsorbed = adsorbed.replace("<v>.5 .5 .5</v>", f"<v>{token} .5 .5</v>")
            source_binding = source(sample_key + ".xml", adsorbed)
            pos_name = sample_key + ".pos"
            position = token if variant else ".5"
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
            assert candidate["label_evidence"] == "unavailable"
            assert abs(candidate["additivity_residual"]) <= candidate["additivity_tolerance"]
        bad_label = deepcopy(regression)
        bad_label["additional_batches"][0]["labels"][-1]["label"] += 0.01
        bad_columns = deepcopy(candidates)
        bad_columns[0]["columns"].reverse()
        missing_columns = deepcopy(candidates)
        missing_columns[0]["columns"].pop()
        duplicate = dict(
            request, candidate_explanation=dict(feature_matrices=[regression["feature_matrix"]])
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
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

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
            composition="FeO",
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
        common = dict(
            server="ml-train",
            tool="ml_train_evaluate_predictions",
            arguments=dict(project_root=str(tmp_path)),
        )
        trained_args = dict(common, arguments=dict(common["arguments"], request=regression))
        trained = call("chem_compute_call_tool", trained_args)["result"]["receipt"]
        base = dict(
            operation="feature_explanation_v1",
            scope="training",
            regression=regression,
            regression_receipt=trained,
            expected_artifact_sha256=trained["artifact_sha256"],
            replay_model=True,
            ablate=False,
            permutation_repeats=0,
            bootstrap_repeats=80,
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
                            ranking=dict(removed_features=removed, k=1, degeneracy=0.0),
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
                    item("signal", ["signal", "copy"]),
                    item("constant", ["constant"]),
                    item("unknown", ["missing"]),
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
        ranking = signal["ranking"]
        cohort = ranking["cohorts"][0]
        assert cohort["top_k_before"] == cohort["top_k_after"] == ["c1"]
        assert cohort["near_degenerate_before"] == ["c1"]
        assert cohort["near_degenerate_after"] == [f"c{i}" for i in range(1, 9)]
        assert ranking["material_membership_change"]["fraction_changed"] == pytest.approx(7 / 8)
        assert ranking["material_top_k_membership_change"]["fraction_changed"] == 0
        assert cohort["boundary_tied_after"]
        assert (
            ranking["material_membership_change"]["interval"]["status"]
            == "descriptive_resampling_range"
        )
        assert constant["ranking"]["material_membership_change"]["fraction_changed"] == 0
        assert signal["page"]["next_offset"] == 3
