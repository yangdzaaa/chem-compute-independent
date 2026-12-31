"""Project-local grouped descriptors, without manual numeric row transcription."""

import csv
import json
from hashlib import sha256
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_grouped_parity_mcp import _save
from packages.chem_compute_ml.tests.test_portable_reopen_mcp import _server


def _table(path: Path) -> tuple[JsonDict, list[JsonDict]]:
    rows = []
    for i in range(32):
        x = i / 10 if i != 1 else 0.
        rows.append(dict(
            sample_id=f"m{i}", material_id=f"surface{i//2}", parent_id=f"cat{i//4}",
            source_sha256=sha256(str(i).encode()).hexdigest(), rotation_group=f"rot{i//2}",
            width=x, strain=x*x, width_unit="eV", strain_unit="1", status="ok",
            activity=3*x+.25, activity_unit="eV", transfer=1-x, transfer_unit="e",
        ))
    request = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="grouped-csv",
    )["request"]
    request["rows"]["csv_path"] = str(path)
    _write(request, rows)
    return request, rows


def _write(request: JsonDict, rows: list[JsonDict]) -> None:
    path = Path(request["rows"]["csv_path"])
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    request["rows"]["expected_file_sha256"] = sha256(path.read_bytes()).hexdigest()


def test_descriptor_csv_to_grouped_parity(tmp_path: Path) -> None:
    path = tmp_path / "activity.csv"
    query, rows = _table(path)
    inline = dict(query, rows=[
        dict(
            {key: row[key] for key in ("sample_id", "material_id", "parent_id", "source_sha256", "rotation_group")},
            values=[row["width"], row["strain"]], label=row["activity"],
        ) for row in rows
    ])
    assert len(json.dumps(query)) < len(json.dumps(inline)) // 4
    with _server(tmp_path) as ml:
        result = ml(query)
        assert "receipt" in result, str(result)[:500]
        fit = result["receipt"]
        audit = fit["table_audit"]
        assert audit["repeated_feature_label_pairs"] == 1
        assert audit["checked_unit_columns"] == ["activity_unit", "strain_unit", "transfer_unit", "width_unit"]
        assert audit["file_sha256"] == query["rows"]["expected_file_sha256"]
        assert fit["predictions"] == ml(inline)["receipt"]["predictions"]
        other = dict(query, target=query["rows"]["other_targets"][0],
                     rows=dict(query["rows"], other_targets=[query["target"]]))
        second = ml(other)["receipt"]
        assert second["request"]["target"]["unit"] == "e"
        assert [p["fold"] for p in second["predictions"]] == [p["fold"] for p in fit["predictions"]]
        for parent in {row["parent_id"] for row in rows}:
            assert len({p["fold"] for p, row in zip(fit["predictions"], rows, strict=True)
                        if row["parent_id"] == parent}) == 1
        parity = dict(_save(tmp_path / "model.json", result), operation="grouped_parity_v1",
                      scope="out_of_fold", export_format="csv")
        assert "training_median" in ml(parity)["receipt"]["export"]["content"]
        path.write_bytes(path.read_bytes()+b"\n")
        assert "grouped_csv_digest_mismatch" in ml(query)["message"]
        for changes, code in (
            (dict(width=""), "grouped_csv_missing_or_invalid_number"),
            (dict(status="failed"), "grouped_csv_ineligible"),
            (dict(transfer_unit="eV"), "grouped_csv_unit_mismatch"),
            (dict(source_sha256=rows[0]["source_sha256"].upper()), "duplicate_source"),
            (dict(sample_id="m0"), "duplicate_sample"),
        ):
            _write(query, [*rows[:-1], dict(rows[-1], **changes)])
            refused = ml(query)
            assert code in refused["message"] and not refused["training_executed"]
