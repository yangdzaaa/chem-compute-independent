"""Report a saved split, preserving within-group weighting without fitting again."""

import csv
import io
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree

import numpy as np
import pytest
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.dataset_ops import _read_csv_rows
from chem_compute_ml.matrix_regression import digest
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_portable_reopen_mcp import _server
from packages.chem_compute_ml.tests.test_transfer_explanation_mcp import _transfer


def _save(path: Path, result: JsonDict) -> JsonDict:
    path.write_text(json.dumps(result))
    return dict(receipt_path=str(path), expected_file_sha256=sha256(path.read_bytes()).hexdigest())


def _check_svg(report: JsonDict) -> None:
    artifact = report["export"]
    content = artifact["content"]
    assert sha256(content.encode()).hexdigest() == artifact["sha256"]
    doc = ElementTree.fromstring(content)
    assert not doc.findall(".//{*}script")
    assert len(doc.findall(".//{*}title")) == 24
    assert len(doc.findall(".//{*}circle")) == 23
    assert doc.findtext("{*}metadata") == report["points_sha256"]
    text = list(doc.itertext())
    assert "Reference energy (eV)" in text and "Predicted energy (eV)" in text
    assert any("prediction - label:" in s for s in text)


def test_project_parity_from_pinned_mcp_receipt(tmp_path: Path) -> None:
    batch = _transfer()
    sample = "=test<script>x</script>"
    for i, item in enumerate(batch["rows"]):
        item["label_evidence"] = dict(kind="dft", method="synthetic", unit="eV",
                                      artifact_sha256=digest(["result", i]), observation_id=f"obs-{i}")
    batch["rows"][-2]["sample_id"] = "'" + sample
    batch["rows"][-1].update(sample_id=sample, values=[3., -6., 400., 1.], label=-9.)
    weights = {sample: 4.}
    query = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="grouped-parity",
    )["request"]
    path = tmp_path / "saved.json"
    with _server(tmp_path) as train:
        result = train(batch)
        fit = result["receipt"]
        assert "artifact" not in fit
        query.update(_save(path, result), scope="independent_test", evaluation_weights=weights)
        original = dict(
            operation="feature_explanation_v1", scope="independent_test", evaluation_weights=weights,
            regression=batch, regression_receipt=fit, expected_regression_receipt_sha256=digest(fit),
            permutation_repeats=0, bootstrap_repeats=0, ablate=False, source_kind="synthetic",
        )
        explanation = train(original)["receipt"]
    with _server(tmp_path) as ml:
        fresh = ml(query)
        assert "receipt" in fresh, str(fresh)[:500]
        assert not fresh["training_executed"] and not fresh["independent_validation"]
        report = fresh["receipt"]
        assert not report["refitted"] and not report["inference_executed"]
        assert report["evaluation_weights_sha256"] == explanation["methods"]["evaluation_weights"]["sha256"]
        for key in ("model", "training_median"):
            assert report["overall"][key] == pytest.approx(explanation["metrics"][key])
        assert report["outside_selected_marginals"]["status"] == "single_group_descriptive_only"
        assert report["within_selected_marginals"]["model"]["rows"] == 23
        _check_svg(report)
        data = ml(dict(query, export_format="csv", review=dict(limit=24)))["receipt"]
        assert data["points_sha256"] == report["points_sha256"]
        rows = list(csv.DictReader(io.StringIO(data["export"]["content"])))
        assert len(rows) == 24 and all(r["fold"] == "test" for r in rows)
        assert rows[-1]["sample_id"] == "'" + sample
        assert rows[-2]["sample_id"] == "''" + sample
        for export in (data["export"], data["review"]["export"]):
            assert "remove one leading apostrophe" in export["text_escaping"]
            records, _ = _read_csv_rows(export["content"].encode())
            assert len({r["sample_id"] for r in records}) == 24
            for r in records:
                assert r["sample_id"].removeprefix("'") == batch["rows"][int(r["request_index"])]["sample_id"]
        assert rows[-1]["label_artifact_sha256"] == digest(["result", len(batch["rows"]) - 1])
        assert rows[-1]["label_source_verified"] == "False"
        assert "declared observation: " + rows[-1]["observation_id"] in report["export"]["content"]
        violation, = json.loads(rows[-1]["outside_selected_features"])
        expected = [r["values"][0] for r in batch["rows"] if r["split"] == "train"]
        assert violation == dict(
            name="d_center", unit="eV", value=3., train_min=min(expected), train_max=max(expected),
        )
        assert float(rows[-1]["prediction_minus_label"]) == float(rows[-1]["prediction"]) + 9
        for key, pred in (("group_mae", "prediction"), ("baseline_group_mae", "training_median")):
            errors = [abs(float(r[pred]) - float(r["label"])) for r in rows[-2:]]
            assert float(rows[-1][key]) == pytest.approx((errors[0] + 4 * errors[1]) / 5)

        # Deliberately outside the reference axis but inside the selected
        # model range on 23 rows. Calibration saw Cu; the fitted model did not.
        mismatch = ml(dict(query, linear_feature="noise"))["receipt"]
        support = mismatch["transfer"]
        assert support["element_rows"] == dict(seen=0, unseen=24, unknown=0)
        held, = support["unseen_by_element"]
        assert held["element"] == "Cu"
        assert held["model"] == report["overall"]["model"]
        assert held["model_minus_median_group_mae"] == pytest.approx(
            held["model"]["group_mae"] - report["overall"]["training_median"]["group_mae"]
        )
        assert support["overlapping_parent_rows"] == 0
        assert (support["outside_selected_rows"], support["outside_linear_rows"]) == (1, 24)
        inside, outside = support["strata"]
        for part, expected_rows in ((inside, 23), (outside, 1)):
            assert part["training_element_status"] == "unseen" and part["outside_linear_range"]
            assert all(part[k]["rows"] == expected_rows for k in ("model", "training_median", "linear"))
        assert outside["status"] == "single_group_descriptive_only"
        assert outside["outside_selected_marginals"] and not inside["outside_selected_marginals"]
        assert outside["model"]["group_mae"] == pytest.approx(abs(float(rows[-1]["prediction_minus_label"])))
        svg = mismatch["export"]["content"]
        assert "parent overlap 0" in svg and "Linear outside 24" in svg
        assert svg.count("outside linear range: True") == 24
        paired = dict(query, linear_feature="d_center")
        compared = ml(paired)["receipt"]
        assert compared["overall"]["model"] == report["overall"]["model"]
        assert compared["overall"]["training_median"] == report["overall"]["training_median"]
        assert "Linear (d_center)" in compared["export"]["content"]
        line, = compared["linear_reference"]["fits"]
        y = [r["label"] for r in batch["rows"] if r["split"] == "train"]
        slope, intercept = np.polyfit(expected, y, 1)
        assert line["slope"] == pytest.approx(slope) and line["intercept"] == pytest.approx(intercept)
        table = ml(dict(paired, export_format="csv"))["receipt"]
        assert table["points_sha256"] == compared["points_sha256"]
        paired_rows = list(csv.DictReader(io.StringIO(table["export"]["content"])))
        assert float(paired_rows[-1]["linear_prediction"]) == pytest.approx(3*slope + intercept)
        paired_errors = [abs(float(r["linear_prediction_minus_label"])) for r in paired_rows[-2:]]
        assert float(paired_rows[-1]["linear_group_mae"]) == pytest.approx(
            (paired_errors[0] + 4 * paired_errors[1]) / 5
        )
        oof = dict(query, scope="out_of_fold")
        assert "evaluation_weights_out_of_scope" in ml(oof)["message"]
        oof.pop("evaluation_weights")
        oof.pop("export_format")
        summary = ml(oof)["receipt"]
        assert "export" not in summary
        assert summary["overall"]["model"]["rows"] == 32
        assert summary["transfer"]["element_rows"] == dict(seen=0, unseen=32, unknown=0)
        assert summary["transfer"]["outside_linear_rows"] is None
        assert summary["overall"]["model"]["group_mae"] == pytest.approx(fit["group_validation"]["group_mae"])
        assert summary["points_sha256"] != report["points_sha256"]
        raw = ml(dict(oof, export_format="csv"))["receipt"]
        training = list(csv.DictReader(io.StringIO(raw["export"]["content"])))
        assert {r["fold"] for r in training} == {"0", "1"}
        assert all(r["sample_id"].startswith("train-") for r in training)
        assert fmean(abs(float(r["prediction_minus_label"])) for r in training) == pytest.approx(fit["metrics"]["mae"])
        assert len(json.dumps(query)) < len(json.dumps(original)) / 10

        path.write_text("{}")
        assert "saved_regression_file_digest_mismatch" in ml(query)["message"]
        for field, value in (("prediction", 88), ("label", 88), ("baseline_prediction", 88), ("split", "train")):
            changed = deepcopy(fit)
            changed["test_predictions"][0][field] = value
            assert "saved_regression_evaluation_" in ml(dict(query, **_save(path, changed)))["message"]
        changed = deepcopy(fit)
        changed["predictions"][0]["fold"] = 8
        assert "saved_regression_evaluation_drift" in ml(dict(oof, **_save(path, changed)))["message"]
        del changed["test_predictions"]
        assert "missing_evaluation_rows" in ml(dict(query, **_save(path, changed)))["message"]


def test_two_saved_models_adhere_to_one_cohort_and_plot(tmp_path: Path) -> None:
    batch = dict(_transfer(), leave_out_by="element")
    for item in batch["rows"]:
        if item["split"] == "calibration":
            item["element"] = "Ag"
    batch["rows"][-1]["values"] = [12., -24., 400., 3.]
    alternate = dict(batch, seed=123, trees=5, select_k=4, rows=list(reversed(batch["rows"])))
    with _server(tmp_path) as ml:
        response = ml(batch)
        assert response["status"] == "ok", str(response)[:360]
        first = response["receipt"]
        second = ml(alternate)["receipt"]
        assert first["request"]["rows"][0] == second["request"]["rows"][-1]
        path = tmp_path / "b.json"
        query = dict(operation="grouped_parity_v1", **_save(tmp_path / "a.json", first),
                     compare_to=_save(path, second), export_format="csv")
        for scope, key, count in (("out_of_fold", "predictions", 32), ("independent_test", "test_predictions", 24)):
            sample = first[key][-1]["sample_id"]
            query.update(scope=scope, evaluation_weights={sample: 3.})
            output = ml(query)
            assert output["status"] == "ok", str(output)[:340]
            assert not output["training_executed"] and not output["independent_validation"]
            result = output["receipt"]
            assert not result["refitted"] and not result["inference_executed"]
            a, b = [{p["sample_id"]: p["prediction"] for p in ref[key]} for ref in (first, second)]
            rows = list(csv.DictReader(io.StringIO(result["export"]["content"])))
            assert len(rows) == count and {r["sample_id"] for r in rows} == a.keys() == b.keys()
            weights: dict[str, list[tuple[float, float]]] = {row["group"]: [] for row in rows}
            figure = ml(dict(query, export_format="svg"))["receipt"]
            assert figure["points_sha256"] == result["points_sha256"]
            svg = ElementTree.fromstring(figure["export"]["content"])
            low = min(min(a.values()), min(b.values()), min(float(r["label"]) for r in rows))
            high = max(max(a.values()), max(b.values()), max(float(r["label"]) for r in rows))
            marks = [node for node in svg.iter() if node.find("{*}title") is not None]
            assert len(marks) == count * 2
            if scope == "independent_test":
                extreme = next(r for r in rows if r["sample_id"] == batch["rows"][-1]["sample_id"])
                assert len(json.loads(extreme["comparison_outside_selected_features"])) == 4
                assert "1 more outside selected ranges" in figure["export"]["content"]
            for index, row in enumerate(rows):
                sid = row["sample_id"]
                assert row["unit"] == "eV" and row["scope"] == scope
                assert second["request"]["rows"][int(row["comparison_request_index"])]["sample_id"] == sid
                label = float(row["label"])
                assert float(row["prediction"]) == a[sid] and float(row["comparison_prediction"]) == b[sid]
                assert float(row["absolute_error"]) == abs(label - a[sid])
                delta = abs(label - a[sid]) - abs(label - b[sid])
                assert float(row["absolute_error_delta"]) == delta
                weights[row["group"]].append((delta, 3. if sid == sample else 1.))
                for mark, estimate in zip(marks[2*index:2*index+2], (b[sid], a[sid]), strict=True):
                    x = 140 + 500 * (label - low) / (high - low)
                    y = 640 - 500 * (estimate - low) / (high - low)
                    assert mark.attrib["transform"] == f"translate({x:.3f} {y:.3f})"
                    assert str(mark.findtext("{*}title")).startswith(sid + " ·")
            errors = ml(dict(query, plot="absolute_error", export_format="svg"))["receipt"]
            assert errors["plot"] == "absolute_error" and errors["points_sha256"] == result["points_sha256"]
            frame = ElementTree.fromstring(errors["export"]["content"])
            assert "A |error| · energy (eV)" in list(frame.itertext())
            assert "B |error| · energy (eV)" in list(frame.itertext())
            high = max(float(row[k]) for row in rows for k in ("absolute_error", "comparison_absolute_error"))
            marks = [node for node in frame.iter() if node.find("{*}title") is not None]
            for mark, row in zip(marks, rows, strict=True):
                x = 140 + 500 * float(row["absolute_error"]) / high
                y = 640 - 500 * float(row["comparison_absolute_error"]) / high
                assert mark.attrib["transform"] == f"translate({x:.3f} {y:.3f})"
                assert str(mark.findtext("{*}title")).startswith(row["sample_id"] + " ·")
            expected = {g: sum(d*w for d, w in vals) / sum(w for _, w in vals) for g, vals in weights.items()}
            assert result["model_comparison"]["model_minus_comparison_group_mae"] == pytest.approx(
                fmean(expected.values())
            )
            for row in rows:
                assert float(row["model_minus_comparison_group_mae"]) == pytest.approx(expected[row["group"]])
        assert "absolute_error_plot_requires_svg" in ml(dict(query, plot="absolute_error"))["message"]
        assert "parity_choose_saved_comparison" in ml(dict(query, linear_feature="noise"))["message"]
        solo = dict(query, plot="absolute_error", export_format="svg")
        solo.pop("compare_to")
        for options, name in [({}, "Training median"), ({"linear_feature": "noise"}, "Linear")]:
            baseline = ml(dict(solo, **options))["receipt"]
            assert "Unseen elements" in baseline["export"]["content"]
            assert "element: unseen Cu" in baseline["export"]["content"]
            assert name + " |error| · energy (eV)" in baseline["export"]["content"]
        changed = ml(dict(alternate, target=dict(batch["target"], unit="meV")))["receipt"]
        assert "parity_incompatible_target" in ml(dict(query, compare_to=_save(path, changed)))["message"]
        changed = deepcopy(second)
        changed["test_predictions"].pop()
        assert "evaluation_membership_mismatch" in ml(dict(query, compare_to=_save(path, changed)))["message"]
        second["test_predictions"][0]["prediction"] += 10
        assert "evaluation_metric_mismatch" in ml(dict(query, compare_to=_save(path, second)))["message"]


def test_reordered_group_kfold_matches_members_not_fold_numbers(tmp_path: Path) -> None:
    batch = _transfer()
    alternate = dict(batch, rows=list(reversed(batch["rows"])), seed=54, select_k=3, trees=4)
    with _server(tmp_path) as ml:
        first = ml(batch)["receipt"]
        second = ml(alternate)["receipt"]
        path = tmp_path / "b.json"
        query = dict(operation="grouped_parity_v1", **_save(tmp_path / "a.json", first),
                     compare_to=_save(path, second), export_format="csv", scope="out_of_fold")
        out = ml(query)
        assert out["status"] == "ok", str(out)[:340]
        rows = list(csv.DictReader(io.StringIO(out["receipt"]["export"]["content"])))
        a, b = [{r["sample_id"]: r for r in model["predictions"]} for model in (first, second)]
        assert {row["sample_id"] for row in rows} == a.keys() == b.keys()
        for row in rows:
            sid = row["sample_id"]
            assert int(row["fold"]) == a[sid]["fold"]
            assert int(row["comparison_fold"]) == b[sid]["fold"]
            assert float(row["comparison_prediction"]) == b[sid]["prediction"]
        held = ml(dict(query, scope="independent_test"))["receipt"]
        for report, metric in [(out["receipt"], "group_validation"), (held, "test_group_validation")]:
            delta = first[metric]["group_mae"] - second[metric]["group_mae"]
            assert report["model_comparison"]["model_minus_comparison_group_mae"] == pytest.approx(delta)
        # Four folds cannot share a bijection with two, even on identical rows.
        changed = ml(dict(alternate, folds=4))["receipt"]
        assert "incompatible_partitions" in ml(dict(query, compare_to=_save(path, changed)))["message"]


def test_filtered_review_keeps_original_metrics_and_distinguishes_label_spread(tmp_path: Path) -> None:
    batch = dict(_transfer(), coverage=.75)
    for row in batch["rows"]:
        if row["split"] == "calibration":
            # Wide retained bounds: only one test row misses, but its full
            # two-row group fails, irrespective of review filters or weights.
            row["label"] += 20
        row.update(task_id="job-" + row["sample_id"], structure_sha256=digest(row["material_id"]))
    held = [r for r in batch["rows"] if r["split"] == "test"]
    # An in-range declared repeat with a different observed value, but a small
    # residual; separately an extreme extrapolation with no comparable repeat.
    held[1].update(species="CO", values=held[0]["values"], label=held[0]["label"] + .8)
    held[-1].update(values=[4., -8., 400., 1.], label=-45.)
    with _server(tmp_path) as ml:
        fit = ml(batch)
        assert "receipt" in fit, fit.get("message")
        query = dict(
            operation="grouped_parity_v1", scope="independent_test",
            **_save(tmp_path / "full.json", fit),
        )
        original = ml(query)["receipt"]
        query["review"] = dict(min_absolute_error=20., label_tolerance=.4, limit=4)
        screened = ml(query)
        assert "receipt" in screened, screened.get("message")
        assert not screened["training_executed"] and not screened["receipt"]["inference_executed"]
        report = screened["receipt"]
        assert report["overall"] == original["overall"] and report["points_sha256"] == original["points_sha256"]
        review = report["review"]
        assert review["population"] == 24 and review["matched"] == 3
        records = list(csv.DictReader(io.StringIO(review["export"]["content"])))
        assert {r["sample_id"] for r in records} == {r["sample_id"] for r in (held[0], held[1], held[-1])}
        extreme = records[0]
        assert extreme["task_id"] == held[-1]["task_id"] and extreme["parent_id"] == held[-1]["parent_id"]
        assert extreme["range_status"] == "outside_selected_ranges"
        assert extreme["label_check"] == "no_comparable_repeat" and extreme["unit"] == "eV"
        for repeat in records[1:]:
            assert repeat["label_check"] == "spread_above_tolerance"
            assert repeat["range_status"] == "within_selected_ranges_only"
            assert float(repeat["repeat_label_span"]) == pytest.approx(.8)
            assert repeat["peer_task_id"] != repeat["task_id"]
            assert repeat["structure_sha256"] == held[0]["structure_sha256"]
        limited = ml(dict(query, review=dict(limit=1)))["receipt"]["review"]
        assert limited["matched"] == 24 and limited["omitted"] == 23
        assert limited["rows"][0]["sample_id"] == original["parent_diagnostics"]["worst_sample"]["sample_id"]
        assert ml(dict(query, scope="out_of_fold"))["receipt"]["review"]["matched"] == 0

        saved = fit["receipt"]["calibration"]
        assert report["intervals"]["row_coverage"] == pytest.approx(23 / 24)
        assert report["intervals"]["group_coverage"] == pytest.approx(11 / 12)
        worst = original["parent_diagnostics"]["worst_sample"]
        assert worst["interval_covered"] is False and worst["training_element_status"] == "unseen"
        assert float(extreme["interval_upper"]) == worst["prediction"] + saved["radius"]
        assert extreme["interval_covered"] == "False" and extreme["interval_status"] == "empirical"
        alternate = ml(dict(batch, coverage=.95, rows=list(reversed(batch["rows"]))))["receipt"]
        paired = dict(query, compare_to=_save(tmp_path / "other.json", alternate),
                      evaluation_weights={extreme["sample_id"]: 5.})
        checked = ml(dict(paired, export_format="csv"))["receipt"]
        assert checked["intervals"] == original["intervals"]
        assert checked["model_comparison"]["intervals"]["status"] == "insufficient_calibration_groups"
        all_rows = list(csv.DictReader(io.StringIO(checked["export"]["content"])))
        assert sum(row["interval_group_covered"] == "False" for row in all_rows) == 2
        expected = {r["sample_id"]: r for r in saved["tests"]}
        for row in all_rows:
            assert float(row["interval_lower"]) == expected[row["sample_id"]]["lower"]
            assert "comparison_interval_lower" not in row and row["comparison_interval_nominal"] == "0.95"
        graphic = ml(dict(paired, export_format="svg"))["receipt"]["export"]["content"]
        assert "11/12 groups covered" in graphic and "B: insufficient calibration" in graphic
        assert graphic.count("eV · covered: False") == 1
        assert "intervals" not in ml(dict(query, scope="out_of_fold"))["receipt"]
        saved["tests"][0]["upper"] += 1.
        altered = _save(tmp_path / "drift.json", fit)
        assert "saved_regression_interval_drift" in ml(dict(query, **altered))["message"]


def test_two_group_saved_predictions_are_descriptive_not_an_explanation(tmp_path: Path) -> None:
    batch = _transfer()
    batch.pop("coverage")
    batch["rows"] = [{k: v for k, v in r.items() if k != "split"} for r in batch["rows"][:4]]
    with _server(tmp_path) as ml:
        fit = ml(batch)["receipt"]
        query = dict(operation="grouped_parity_v1", scope="out_of_fold", **_save(tmp_path / "two.json", fit))
        output = ml(dict(query, export_format="svg"))
        assert not output["training_executed"] and not output["independent_validation"]
        figure = output["receipt"]
        assert figure["single_training_group_folds"] == [0, 1]
        assert "one training group" in figure["export"]["content"]
        sheet = ml(dict(query, export_format="csv"))["receipt"]
        assert sheet["points_sha256"] == figure["points_sha256"]
        rows = list(csv.DictReader(io.StringIO(sheet["export"]["content"])))
        assert len(rows) == 4 and {r["training_groups"] for r in rows} == {"1"}
        assert {r["sample_id"]: float(r["prediction"]) for r in rows} == {
            r["sample_id"]: r["prediction"] for r in fit["predictions"]
        }
        explain = ml(dict(operation="feature_explanation_v1", regression=batch, scope="out_of_fold",
                          regression_receipt=fit, expected_regression_receipt_sha256=digest(fit),
                          source_kind="synthetic", permutation_repeats=0, bootstrap_repeats=0, ablate=False))
        assert "insufficient_training_groups" in explain["message"]


def test_legacy_export_check_is_not_an_interval_or_an_oof_prediction(tmp_path: Path) -> None:
    batch = dict(_transfer(), export_model=True)
    path = tmp_path / "previous.json"
    with _server(tmp_path) as ml:
        original = ml(batch)["receipt"]
        expected = {r["sample_id"]: r["prediction"] for r in original["test_predictions"]}

        def plot(receipt: JsonDict) -> JsonDict:
            return ml(dict(operation="grouped_parity_v1", scope="independent_test", export_format="csv",
                           **_save(path, receipt)))

        # Modern partial results must not silently switch evidence sources.
        del original["test_predictions"]
        assert "missing_evaluation_rows" in plot(original)["message"]
        del original["test_transfer"]  # legacy under-calibrated export, no dedicated test records
        report = plot(original)["receipt"]
        rows = list(csv.DictReader(io.StringIO(report["export"]["content"])))
        assert len(rows) == len(expected)
        assert {row["sample_id"]: float(row["prediction"]) for row in rows} == expected
        assert all(r["prediction_origin"] == "export_check" and r["fold"] == "test" for r in rows)
        assert not report["refitted"] and not report["inference_executed"]
        assert report["intervals"]["status"] == "insufficient_calibration_groups"
        assert "interval_lower" not in rows[0]
        assert "missing_evaluation_rows" in plot(dict(original, test_predictions=None))["message"]
        altered = deepcopy(original)
        altered["export_check"][-1]["prediction"] += 1
        assert "export_check_group_mismatch" in plot(altered)["message"]
        original["export_check"].pop(0)
        assert "export_check_mismatch" in plot(original)["message"]


def test_narrow_total_energy_axes_keep_absolute_reference(tmp_path: Path) -> None:
    batch = _transfer()
    for row in batch["rows"]:
        row["label"] = -12461.52387 + row["label"] * 0.0005
    with _server(tmp_path) as ml:
        query = dict(
            operation="grouped_parity_v1", scope="independent_test",
            **_save(tmp_path / "first.json", ml(batch)),
            compare_to=_save(tmp_path / "second.json", ml(dict(batch, rows=batch["rows"][::-1], trees=9, seed=6))),
        )
        table = ml(dict(query, export_format="csv"))["receipt"]
        rows = list(csv.DictReader(io.StringIO(table["export"]["content"])))
        chart = ml(dict(query, export_format="svg"))["receipt"]
        assert chart["points_sha256"] == table["points_sha256"]
        assert not chart["refitted"] and not chart["inference_executed"]
        doc = ElementTree.fromstring(chart["export"]["content"])
        values = [float(r[k]) for r in rows for k in ("label", "prediction", "comparison_prediction")]
        lo, hi = min(values), max(values)
        assert len(rows) == 24 and {r["unit"] for r in rows} == {"eV"}
        assert "Reference energy (eV)" in list(doc.itertext())
        x = doc.findall('.//{*}text[@y="677"]')
        y = doc.findall('.//{*}text[@x="112"]')
        assert len(x) == len(y) == 5
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            assert a.text == b.text and a.text is not None
            assert abs((float(a.text) - lo) / (hi - lo) * 500 - i * 125) <= 0.5
            assert a.attrib["textLength"] == b.attrib["textLength"] == "78"


def test_prospective_review_separates_holdout_siblings_from_directed_challenges() -> None:
    from chem_compute_ml.grouped_csv import ProspectiveCandidate, prospective_review
    from chem_compute_ml.grouped_regression import GroupedRegression

    batch = GroupedRegression.model_validate(_transfer())
    held = ProspectiveCandidate(
        sample_id="a", element="Cu", parent_id="test-11", material_id="m", rotation_group="r",
        selection_basis="predeclared",
    )
    fresh = ProspectiveCandidate(
        sample_id="b", element="Xe", parent_id="new", material_id="fresh", rotation_group="new",
        selection_basis="predeclared",
    )
    candidates = [
        held, held.model_copy(update=dict(sample_id="sibling", parent_id="alias")),
        fresh, fresh.model_copy(update=dict(sample_id="c")),
        fresh.model_copy(update=dict(sample_id="d", element="W", parent_id="other", material_id="w",
                                     rotation_group="w", selection_basis="error_directed")),
    ]
    report = prospective_review(batch, candidates)
    a, sibling, b, c, d = report["records"]
    assert a["parent_scope"] == "held_out_parent" and sibling["linked_partitions"] == ["test"]
    assert sibling["purpose"] == "linked_family_diagnostic_only"
    # No shared candidate fields: only the archived test row links these two aliases.
    other = held.model_copy(update=dict(sample_id="z", material_id="test-11", parent_id="p2", rotation_group="r2"))
    for pool in ([held, other], [other, held]):
        linked = prospective_review(batch, pool)["records"]
        assert {r["candidate_family"] for r in linked} == {"a"}
        assert all(r["linked_partitions"] == ["test"] for r in linked)
    assert a["element_partitions"] == ["calibration", "test"]
    assert b["candidate_family"] == c["candidate_family"] and b["purpose"] == "review_new_element_reservation"
    assert d["purpose"] == "directed_challenge_only" and not report["independent_validation"]
    with pytest.raises(ValueError, match="repeated_identity"):
        prospective_review(batch, [held.model_copy(update=dict(sample_id=batch.rows[0].sample_id))])


def test_prospective_csv_preserves_literal_id_and_pins_unlabelled_rows() -> None:
    from chem_compute_ml.grouped_csv import ProspectiveCsv, prospective_csv_review
    from chem_compute_ml.grouped_regression import GroupedRegression

    batch = GroupedRegression.model_validate(_transfer())
    raw = b"element,parent_id,sample_id,selection_basis\nCu,test-11,001,\n"
    table = ProspectiveCsv(csv_path="pool.csv", expected_file_sha256=sha256(raw).hexdigest())
    review = prospective_csv_review(batch, table, raw)
    record, = review["records"]
    assert record["sample_id"] == "001" and record["csv_record_number"] == 2
    assert record["selection_basis"] == "unknown" and record["linked_partitions"] == ["test"]
    assert review["file_sha256"] == table.expected_file_sha256 and not review["source_verified"]
    with pytest.raises(ValueError, match="digest_mismatch"):
        prospective_csv_review(batch, table, raw + b" ")
    labelled = raw.replace(b"selection_basis", b"label")
    with pytest.raises(ValueError, match="undeclared_column:label"):
        prospective_csv_review(batch, table.model_copy(update={"expected_file_sha256": sha256(labelled).hexdigest()}), labelled)


def test_budget_veto_projects_complete_prospective_families_before_ranking() -> None:
    from chem_compute_ml.grouped_csv import ProspectiveCandidate, prospective_review
    from chem_compute_ml.grouped_regression import GroupedRegression
    from chem_compute_ml.round_budget import RoundBudget, prospective_exclusions

    batch = GroupedRegression.model_validate(_transfer())
    pool = [
        ProspectiveCandidate(
            sample_id=k, element="Fe", parent_id=k, material_id=m, rotation_group=r, selection_basis="predeclared",
        )
        for k, m, r in (
            ("renamed", "bridge", "test-01"), ("alias", "bridge", "other"),
            ("reserved", "pending", "r1"), ("sibling", "pending", "r2"),
            ("manual", "m", "r3"), ("eligible", "fresh", "r4"),
        )
    ]
    scores = [dict(candidate_ref=c.sample_id, parent_ref=c.parent_id) for c in pool]
    budget = RoundBudget(
        unit="slot", total=2, spent=0, reserved=0, max_new_parents=2,
        candidates={c.sample_id: dict(cost=1, parent_ref=c.parent_id) for c in pool},
        held_out_parent_refs=("reserved",), exclude_candidates=("manual",),
    )
    for order in (pool, pool[::-1]):
        records = prospective_review(batch, order)["records"]
        assert prospective_exclusions(budget, records, scores, set()) == (
            "alias", "manual", "renamed", "reserved", "sibling",
        )
    with pytest.raises(ValueError, match="exact_pool"):
        prospective_exclusions(budget, records, scores[1:], set())
    scores[-1]["identity_refs"] = dict(rotation_group="test-02")
    with pytest.raises(ValueError, match="identity_mismatch"):
        prospective_exclusions(budget, records, scores, set())
    scores[-1] = dict(candidate_ref="eligible", parent_ref="alias")
    with pytest.raises(ValueError, match="parent_mismatch"):
        prospective_exclusions(budget, records, scores, set())
