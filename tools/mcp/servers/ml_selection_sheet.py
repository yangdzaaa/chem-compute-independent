"""Editable selection worksheet for an already source-bound single-target electronic pool."""

import csv
import io
import re
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.grouped_csv import MAX_TABLE_BYTES, CsvReference
from chem_compute_ml.matrix_regression import digest

from servers.ml_reopen import read_table

_GROUPS = ("material_id", "parent_id", "rotation_group", "species", "element", "material_class")
_FIELDS = ("pick", "sample_id", "prediction", "target", "unit", "cost", "cost_unit", *_GROUPS,
           "task_id", "source_sha256", "model_sha256", "pool_sha256", "review_sha256")


def _identifier(text: str) -> str:
    # Explicit string prefixes prevent spreadsheet conversion of values like 001 or 1E8.
    if text.startswith("id:"):
        return text[3:]
    if not text or text[0] in "=+-@" or text[0].isdigit():
        raise ValueError("manual_csv_use_id_prefix_for_numeric_or_special_ids")
    return text


def _read(project: Path, source: CsvReference) -> tuple[dict[str, dict[str, str]], list[str]]:
    try:
        data = read_table(project, source)
        if len(data) > MAX_TABLE_BYTES or sha256(data).hexdigest() != source.expected_file_sha256:
            raise ValueError("manual_csv_size_or_digest_mismatch")
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if sorted(reader.fieldnames or []) != sorted(_FIELDS):
            raise ValueError("manual_csv_header_mismatch")
        records: dict[str, dict[str, str]] = {}
        picks: list[str] = []
        for row in reader:
            if None in row or None in row.values() or not row["sample_id"].startswith("id:"):
                raise ValueError("manual_csv_invalid_row")
            sid = row["sample_id"][3:]
            if sid in records or len(records) >= 1000:
                raise ValueError("manual_csv_duplicate_or_excess_rows")
            if row["pick"].lower() == "x":
                picks.append(sid)
            elif row["pick"]:
                raise ValueError("manual_csv_mark_choices_with_x")
            records[sid] = row
    except (OSError, csv.Error, UnicodeError) as exc:
        raise ValueError("manual_csv_unreadable") from exc
    if not picks:
        raise ValueError("manual_csv_no_choices")
    return records, picks


def _priced(sid: str, row: dict[str, str]) -> JsonDict:
    if not re.fullmatch("[1-9][0-9]{0,14}", row["cost"]):
        raise ValueError("manual_csv_integer_cost_required:" + sid)
    return dict(sample_id=sid, cost=int(row["cost"]), **{k: _identifier(row[k]) for k in _GROUPS if row[k]})


def _template(receipt: JsonDict, request: JsonDict, settings: JsonDict) -> list[dict[str, str]]:
    pool = receipt["page"]["pool_sha256"]
    binding = digest([pool, settings])
    metadata = {
        sid: item for data in request.get("datasets") or [request.get("dataset")] if data
        for sid, item in data["sample_metadata"].items()
    }
    rows = []
    for point, link in zip(receipt["predictions"], receipt["input_links"], strict=True):
        sid = point["sample_id"]
        if link["sample_id"] != sid or not link.get("task_id"):
            raise ValueError("manual_csv_missing_task_or_source")
        known = metadata.get(sid, {})
        row = dict(
            pick="", sample_id="id:" + sid, task_id="id:" + link["task_id"], cost="",
            prediction=format(point["prediction"], ".12g"), target="target:" + receipt["target"]["name"],
            unit="unit:" + receipt["target"]["unit"], cost_unit="unit:" + settings["cost_unit"],
            source_sha256="sha256:" + link["source_sha256"], model_sha256="sha256:" + receipt["artifact_sha256"],
            pool_sha256="sha256:" + pool, review_sha256="sha256:" + binding,
        )
        row.update({k: "id:" + known[k] if isinstance(known.get(k), str) and known[k] else "" for k in _GROUPS})
        rows.append(row)
    return rows


def review_selection(
    project: Path, raw: JsonDict, predict: Callable[[JsonDict], JsonDict],
) -> JsonDict:
    """Template creation never selects. Import retains spreadsheet order only for explicit choices."""
    settings = dict(raw["acquisition"])
    source = settings.pop("rows")
    if (
        not raw["artifact"].get("identity_bound") or raw.get("screen") or "manual_sample_ids" in settings
        or raw.get("page_offset") or raw.get("page_size") or raw.get("compact")
        or raw.get("expected_prediction_sha256") or raw.get("expected_analysis_sha256")
    ):
        raise ValueError("manual_csv_requires_complete_bound_electronic_prediction")
    matrices = raw.get("feature_matrices") or [raw.get("feature_matrix")]
    if not all(isinstance(m, dict) for m in matrices):
        raise ValueError("manual_csv_requires_electronic_matrix")
    ids = [sid for matrix in matrices for sid in matrix["samples"]]
    if not 1 <= len(ids) <= 1000:
        raise ValueError("manual_csv_requires_1_to_1000_samples")
    request = dict(raw, page_size=1000)
    request.pop("acquisition")
    table = None
    if source != "review_csv":
        table = CsvReference.model_validate(source)
        records, picks = _read(project, table)
        if records.keys() != set(ids):
            raise ValueError("manual_csv_pool_membership_mismatch")
        request["acquisition"] = dict(
            settings, rows=[_priced(sid, records[sid]) for sid in ids], manual_sample_ids=picks,
        )
    receipt = predict(request)
    expected = _template(receipt, request, settings)
    if table is not None:
        # No column supplied by the spreadsheet authenticates another column.
        # Rebuild all fixed cells from the caller's pinned model and verified full pool.
        for sid, original in zip(ids, expected, strict=True):
            row = records[sid]
            try:
                displayed = Decimal(row["prediction"])
            except InvalidOperation as exc:
                raise ValueError("manual_csv_invalid_prediction:" + sid) from exc
            if any(
                row[k] != v for k, v in original.items()
                if k not in ("pick", "cost", "prediction") and (k not in _GROUPS or v)
            ) or not displayed.is_finite() or displayed != Decimal(original["prediction"]):
                raise ValueError("manual_csv_original_record_mismatch:" + sid)
        return dict(receipt, selection_sheet=dict(
            file_sha256=table.expected_file_sha256, requested=picks,
            priced_rows=request["acquisition"]["rows"],
            selected=[r["sample_id"] for r in receipt["acquisition"]["selected"]],
            preview_only=True, submission_requested=False,
        ))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_FIELDS)
    writer.writeheader()
    writer.writerows(expected)
    text = output.getvalue()
    if len(text.encode()) > MAX_TABLE_BYTES:
        raise ValueError("manual_csv_exceeds_4_mib")
    return dict(receipt, selection_sheet=dict(
        csv=text, sha256=sha256(text.encode()).hexdigest(), preview_only=True, submission_requested=False,
        editable="pick (x or blank), cost for every row, missing group and context fields only",
    ))
