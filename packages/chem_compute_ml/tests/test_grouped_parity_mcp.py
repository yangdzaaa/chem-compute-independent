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
        query.update(_save(path, result), evaluation_weights=weights)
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
        data = ml(dict(query, export_format="csv"))["receipt"]
        assert data["points_sha256"] == report["points_sha256"]
        rows = list(csv.DictReader(io.StringIO(data["export"]["content"])))
        assert len(rows) == 24 and all(r["fold"] == "test" for r in rows)
        assert rows[-1]["sample_id"] == "'" + sample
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
