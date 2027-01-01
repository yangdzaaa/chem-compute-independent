"""Editable selection worksheet for an already source-bound single-target electronic pool."""

import csv
import io
import re
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from math import isfinite
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.grouped_csv import MAX_TABLE_BYTES, CsvReference
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.portable_forest import compact_prediction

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


def _sheet_rows(
    project: Path, source: CsvReference, fields: tuple[str, ...], purpose: str,
) -> dict[str, dict[str, str]]:
    try:
        data = read_table(project, source)
        if len(data) > MAX_TABLE_BYTES or sha256(data).hexdigest() != source.expected_file_sha256:
            raise ValueError(f"{purpose}_csv_size_or_digest_mismatch")
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if sorted(reader.fieldnames or []) != sorted(fields):
            raise ValueError(f"{purpose}_csv_header_mismatch")
        records: dict[str, dict[str, str]] = {}
        for row in reader:
            if None in row or None in row.values() or not row["sample_id"].startswith("id:"):
                raise ValueError(f"{purpose}_csv_invalid_row")
            sid = row["sample_id"][3:]
            if sid in records or len(records) >= 1000:
                raise ValueError(f"{purpose}_csv_duplicate_or_excess_rows:{sid}")
            records[sid] = row
    except (OSError, csv.Error, UnicodeError) as exc:
        raise ValueError(f"{purpose}_csv_unreadable") from exc
    return records


def _read(project: Path, source: CsvReference) -> tuple[dict[str, dict[str, str]], list[str]]:
    records = _sheet_rows(project, source, _FIELDS, "manual")
    picks = []
    for sid, row in records.items():
        if row["pick"].lower() == "x":
            picks.append(sid)
        elif row["pick"]:
            raise ValueError("manual_csv_mark_choices_with_x")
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
        or raw.get("page_offset") or raw.get("page_size")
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
    compact = raw.get("compact") is True
    if compact:
        request.pop("compact")  # _template needs the checked per-sample links.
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
    if compact:
        compact_prediction(receipt, receipt["page"]["prediction_sha256"])
        # The worksheet has point values only; never discard requested interval decisions.
        if request.get("interval_policy") != "supported_only":
            receipt.pop("predictions")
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
            response_sheet=_response_sheet(receipt["acquisition"], receipt["target"]),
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


# Keep forecasts out of the response table. In particular a blank outcome
# must never inherit a displayed prediction (or become a measured zero).
_RESPONSE = ("status", "measured_value", "measured_unit", "reference", "settings_hash",
             "reference_available_at", "kind", "method", "artifact_sha256", "observation_id", "reason")
_FIXED = ("sample_id", "task_id", "source_sha256", "plan_sha256", "target", "unit")


def _fixed(plan: JsonDict, target: JsonDict, choice: JsonDict) -> dict[str, str]:
    return dict(
        sample_id="id:" + choice["sample_id"], task_id="id:" + choice["task_id"],
        source_sha256="sha256:" + choice["source_sha256"], plan_sha256="sha256:" + plan["plan_sha256"],
        target="target:" + target["name"], unit="unit:" + target["unit"],
    )


def _response_sheet(plan: JsonDict, target: JsonDict) -> JsonDict:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=(*_FIXED, *_RESPONSE))
    writer.writeheader()
    writer.writerows(_fixed(plan, target, choice) for choice in plan["selected"])
    text = output.getvalue()
    return dict(
        csv=text, sha256=sha256(text.encode()).hexdigest(),
        instructions="Keep all rows. Leave unreported rows blank. For completed enter measured_value and "
                     "measured_unit plus actual label context and evidence as applicable. For pending, "
                     "running, disputed or failed enter status only and optional reason. Not verified measurements.",
    )


def continued_selection(receipt: JsonDict, source: JsonDict) -> JsonDict:
    """Reuse the confirmed prices, never the earlier choices or measurement template."""
    plan = receipt["acquisition"]
    sheet: JsonDict = dict(
        price_binding={key: source[key] for key in ("expected_file_sha256", "expected_plan_sha256")},
        selected=[row["sample_id"] for row in plan["selected"]],
        preview_only=True, submission_requested=False,
        instructions="Reuse the same original confirmed acquisition.rows reference for prices. "
                     "Use this round's plan and digest for feedback.",
    )
    if plan["selected"]:
        sheet["response_sheet"] = _response_sheet(plan, receipt["target"])
    return dict(receipt, selection_sheet=sheet)


def _responses(
    project: Path, source: CsvReference, plan: JsonDict, target: JsonDict, split: bool,
) -> tuple[list[JsonDict], list[JsonDict], JsonDict]:
    records = _sheet_rows(project, source, (*_FIXED, *_RESPONSE), "feedback")
    if records.keys() != {choice["sample_id"] for choice in plan["selected"]}:
        raise ValueError("feedback_csv_plan_membership_mismatch")

    outcomes, labels = [], []
    # Always use plan order, so spreadsheet sorting cannot change the fit.
    for choice in plan["selected"]:
        sid = choice["sample_id"]
        row = records[sid]
        if any(row[k] != v for k, v in _fixed(plan, target, choice).items()):
            raise ValueError("feedback_csv_original_record_mismatch:" + sid)
        if not any(row[k] for k in _RESPONSE):
            continue
        status = row["status"]
        outcomes.append(dict(sample_id=sid, status=status, reason=row["reason"] or None))
        if status != "completed":
            if not status or any(row[k] for k in _RESPONSE if k not in ("status", "reason")):
                raise ValueError("feedback_csv_response_requires_completed:" + sid)
            continue
        if row["measured_unit"] != target["unit"]:
            raise ValueError("feedback_csv_measurement_unit_mismatch:" + sid)
        try:
            value = Decimal(row["measured_value"])
            if ("_" in row["measured_value"] or not value.is_finite() or not isfinite(float(value))
                    or (value and not float(value))):
                raise InvalidOperation
        except InvalidOperation as exc:
            raise ValueError("feedback_csv_invalid_measurement:" + sid) from exc
        label = {k: choice[k] for k in ("sample_id", "task_id", "source_sha256", *_GROUPS) if k in choice}
        label.update(label=float(value), split="train" if split else None)
        label.update({k: row[k] for k in ("reference", "settings_hash", "reference_available_at") if row[k]})
        evidence = {k: row[k] for k in ("kind", "method", "artifact_sha256", "observation_id") if row[k]}
        if evidence:
            label["label_evidence"] = dict(evidence, unit=row["measured_unit"])
        labels.append(label)
    return outcomes, labels, dict(
        plan_sha256=plan["plan_sha256"], file_sha256=source.expected_file_sha256,
        record_order=list(records), completed=[r["sample_id"] for r in labels], measurement_sources_verified=False,
    )


def _assign_measurements(batches: list[JsonDict], labels: list[JsonDict]) -> list[JsonDict]:
    """Match within this round only. Conversion still verifies every task, hash and feature row."""
    owners: dict[str, int] = {}
    measured = {row["sample_id"] for row in labels}
    for index, batch in enumerate(batches):
        if not isinstance(batch, dict) or "labels" in batch or "adsorption_study" in batch:
            raise ValueError("feedback_csv_conflicting_label_sources")
        if len(batches) == 1 and "reuse_descriptors_sha256" in batch:
            return [dict(batch, labels=labels)]
        matrix = batch.get("feature_matrix")
        samples = matrix.get("samples") if isinstance(matrix, dict) else None
        if not isinstance(samples, list) or not all(isinstance(s, str) for s in samples):
            raise ValueError("feedback_csv_requires_matching_matrix:" + str(index + 1))
        for sid in samples:
            if sid not in measured:
                continue
            if sid in owners:
                raise ValueError("feedback_csv_ambiguous_sample:" + sid)
            owners[sid] = index
    groups: list[list[JsonDict]] = [[] for _ in batches]
    for label in labels:
        sid = label["sample_id"]
        if sid not in owners:
            raise ValueError("feedback_csv_missing_sample:" + sid)
        groups[owners[sid]].append(label)
    for index, group in enumerate(groups):
        if not group:
            raise ValueError("feedback_csv_batch_without_measurements:" + str(index + 1))
    return [dict(batch, labels=groups[i]) for i, batch in enumerate(batches)]


def expand_responses(project: Path, raw: JsonDict) -> tuple[JsonDict, list[JsonDict]]:
    """Resolve explicit CSV references only; ordinary feedback still binds every plan and observation."""
    node = raw.get("feedback")
    batches = list(raw.get("additional_batches") or [])
    cursor = len(batches)
    audits = []
    while isinstance(node, dict):
        count = node.get("new_batches", 1)
        if type(count) is not int or count < 0:
            raise ValueError("acquisition_feedback_invalid_batch_count")
        cursor -= count
        if isinstance(node.get("outcomes"), dict):
            if cursor < 0 or "adsorption_study" in raw:
                raise ValueError("feedback_csv_requires_matching_matrices_or_status_only")
            source = CsvReference.model_validate(node["outcomes"])
            outcomes, labels, audit = _responses(project, source, node["plan"], raw["target"], bool(raw.get("coverage")))
            if bool(labels) != bool(count):
                raise ValueError("feedback_csv_use_matching_batches_for_measurements_zero_for_status_only")
            if labels:
                batches[cursor:cursor + count] = _assign_measurements(batches[cursor:cursor + count], labels)
            # _reopen_plans has copied each node, leaving the caller's inputs intact.
            node["outcomes"] = outcomes
            audits.append(audit)
        node = node.get("previous")
    return (dict(raw, additional_batches=batches) if audits else raw), audits
