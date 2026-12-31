"""Expand a pinned numeric table into the ordinary grouped-regression request."""

import csv
import hashlib
import io
import json
import math
from typing import Literal

from chem_compute_core.candidate_eligibility import QUALIFICATION_FIELDS, candidate_exclusion
from chem_compute_core.runtime_support import JsonDict
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from chem_compute_ml.candidate_eligibility import ExactIdentifier
from chem_compute_ml.grouped_regression import Column, GroupedRegression, Sample
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.split_calibration import components

MAX_TABLE_BYTES = 4 * 1024 * 1024
_METADATA = set(Sample.model_fields) - {"values", "label", "label_evidence"}
_REQUIRED = {"sample_id", "material_id", "parent_id"}


class CsvReference(BaseModel):
    """Project CSV instead of inline rows. Other response columns are never descriptors."""

    model_config = ConfigDict(strict=True, extra="forbid")
    csv_path: str = Field(min_length=1)
    expected_file_sha256: str = Field(pattern="^[0-9a-f]{64}$")


class GroupedCsv(CsvReference):
    include_candidates: bool = False
    other_targets: list[Column] = Field(default_factory=list, max_length=32)


class CandidateCsv(CsvReference):
    """An unlabelled CSV pool, optionally the candidate rows of the original mixed table."""

    target: Column
    from_training_table: bool = False
    export_format: Literal["csv"] | None = None


class _Origin(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sample_id: ExactIdentifier
    material_id: ExactIdentifier | None = None
    parent_id: ExactIdentifier | None = None
    rotation_group: ExactIdentifier | None = None
    task_id: ExactIdentifier | None = None
    source_sha256: str | None = Field(default=None, pattern="^[a-fA-F0-9]{64}$")

    @property
    def split(self) -> None:
        return None


class _MixedOrigin(_Origin):
    material_id: ExactIdentifier
    parent_id: ExactIdentifier
    structure_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    element: str | None = None
    species: str | None = None
    material_class: str | None = None
    reference: str | None = None
    settings_hash: str | None = None


def _number(raw: str, field: str, line: int) -> float:
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if "_" in raw or not math.isfinite(value):
        raise ValueError(f"grouped_csv_missing_or_invalid_number:{field}:line_{line}")
    return value


def _parse(
    features: list[Column], table: CsvReference, content: bytes, targets: list[Column],
) -> tuple[list[JsonDict], JsonDict]:
    """Read every row. Do not impute labels, infer identities or drop failed observations."""
    if len(content) > MAX_TABLE_BYTES:
        raise ValueError("grouped_csv_exceeds_4_mib")
    if hashlib.sha256(content).hexdigest() != table.expected_file_sha256:
        raise ValueError("grouped_csv_digest_mismatch")
    mixed = isinstance(table, GroupedCsv) and table.include_candidates
    pool = not targets
    metadata = set(_Origin.model_fields) if pool else _METADATA
    columns = [*features, *targets]
    names = [column.name for column in columns]
    units = {f"{column.name}_unit": column.unit for column in columns}
    reserved = _METADATA | QUALIFICATION_FIELDS | set(units)
    if len(set(map(str.casefold, names))) != len(names) or set(map(str.casefold, names)) & {
        key.casefold() for key in reserved
    }:
        raise ValueError("grouped_csv_ambiguous_column_role")
    stream = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    samples: list[JsonDict] = []
    try:
        header = next(stream, [])
        keys = set(header)
        if len(set(map(str.casefold, header))) != len(header) or any(
            not key or key.strip() != key or not key.isprintable() for key in header
        ):
            raise ValueError("grouped_csv_ambiguous_header")
        required = {"sample_id", *units} if pool else _REQUIRED
        if mixed:
            required = required | {"split", *units}
        if missing := (required | set(names)) - keys:
            raise ValueError(f"grouped_csv_missing_column:{min(missing)}")
        if extra := keys - metadata - QUALIFICATION_FIELDS - set(units) - set(names):
            raise ValueError(f"grouped_csv_undeclared_column:{min(extra)}")
        for row in stream:
            if len(samples) >= 4096:
                raise ValueError("grouped_csv_exceeds_4096_rows")
            if len(row) != len(header):
                raise ValueError(f"grouped_csv_width_mismatch:line_{stream.line_num}")
            record = dict(zip(header, row, strict=True))
            held = record.get("split") in ("test", "calibration")
            if reason := candidate_exclusion(record, csv=True, allow_holdout=held):
                raise ValueError(f"grouped_csv_ineligible:{reason}:line_{stream.line_num}")
            for name in units.keys() & keys:
                if record[name] != units[name]:
                    raise ValueError(f"grouped_csv_unit_mismatch:{name}:line_{stream.line_num}")
            candidate = mixed and record["split"] == "candidate"
            if candidate and record[targets[0].name] != "":
                raise ValueError(f"grouped_csv_labelled_candidate:line_{stream.line_num}")
            fields: JsonDict = {key: record[key] for key in keys & metadata if not pool or record[key] != ""}
            if mixed and (candidate or fields.get("split") == ""):
                fields.pop("split")
            if candidate:
                fields = {k: v for k, v in fields.items() if v != ""}
            elif not pool:
                fields["label"] = _number(record[targets[0].name], targets[0].name, stream.line_num)
            samples.append(dict(
                fields,
                values=[_number(record[c.name], c.name, stream.line_num) for c in features],
            ))
    except csv.Error as exc:
        raise ValueError(f"invalid_grouped_csv:line_{stream.line_num}") from exc
    if not samples:
        raise ValueError("empty_grouped_csv")
    return samples, dict(
        file_sha256=table.expected_file_sha256, rows=len(samples), rows_sha256=digest(samples),
        checked_unit_columns=sorted(units.keys() & keys), source_verified=False,
    )


def expand_csv(raw: JsonDict, table: GroupedCsv, content: bytes) -> tuple[JsonDict, JsonDict]:
    features = TypeAdapter(list[Column]).validate_python(raw["features"])
    target = Column.model_validate(raw["target"])
    samples, audit = _parse(features, table, content, [target, *table.other_targets])
    if table.include_candidates:
        labelled = [i for i, row in enumerate(samples, 2) if "label" in row]
        indices = [i for i, row in enumerate(samples, 2) if "label" not in row]
        if not indices:
            raise ValueError("grouped_csv_candidate_rows_required")
        pool = [samples[i-2] for i in indices]
        samples = [samples[i-2] for i in labelled]
        compact = [dict(sample_id=row["sample_id"], values=row["values"]) for row in pool]
        if raw.get("candidates") and raw["candidates"] != compact:
            raise ValueError("grouped_csv_conflicting_candidates")
        raw = dict(raw, candidates=compact)
        batch = GroupedRegression.model_validate(dict(raw, rows=samples))
        origins = [_MixedOrigin.model_validate({k: v for k, v in row.items() if k != "values"}) for row in pool]
        records = _family_records(batch, list(origins), mixed=True)
        for record, index in zip(records, indices, strict=True):
            record["csv_record_number"] = index
        audit.update(labelled_record_numbers=labelled, candidate_records=records)
    vectors = [tuple(sample["values"]) for sample in samples]
    return dict(raw, rows=samples), dict(
        **audit, other_targets=[column.model_dump() for column in table.other_targets],
        repeated_feature_vectors=len(samples) - len(set(vectors)),
        repeated_feature_label_pairs=len(samples) - len({
            (values, sample["label"]) for values, sample in zip(vectors, samples, strict=True)
        }),
        identity_checks="Declared sample and group keys; equal numeric values do not establish shared origin.",
    )


def check_training_table(
    receipt: JsonDict, table: CsvReference, content: bytes,
) -> JsonDict:
    """Validate both labelled and candidate rows against the stored request and audit."""
    audit = receipt.get("table_audit")
    if not isinstance(audit, dict) or audit.get("file_sha256") != table.expected_file_sha256:
        raise ValueError("parity_source_table_mismatch")
    source = GroupedCsv(
        csv_path=table.csv_path, expected_file_sha256=table.expected_file_sha256,
        other_targets=[Column.model_validate(c) for c in audit["other_targets"]],
        include_candidates="candidate_records" in audit,
    )
    raw = receipt["request"]
    expanded, checked = expand_csv(raw, source, content)
    if checked != audit or GroupedRegression.model_validate(expanded) != GroupedRegression.model_validate(raw):
        raise ValueError("parity_source_records_mismatch")
    return checked


def expand_pool(
    request: JsonDict, batch: GroupedRegression, table: CandidateCsv, content: bytes, receipt: JsonDict,
) -> tuple[JsonDict, JsonDict]:
    """Audit the complete pool before paging. Do not treat it as an electronic matrix."""
    if request.get("acquisition") is not None or request.get("screen") is not None:
        raise ValueError("candidate_csv_prediction_only")
    if table.export_format and request.get("compact"):
        raise ValueError("candidate_csv_export_requires_full_domain")
    if table.from_training_table and "features" not in request:
        request = dict(request, features=receipt["request"]["features"])
    if table.target != batch.target or TypeAdapter(list[Column]).validate_python(request["features"]) != batch.features:
        raise ValueError("candidate_csv_feature_or_target_mismatch")
    if table.from_training_table:
        checked = check_training_table(receipt, table, content)
        if not checked.get("candidate_records"):
            raise ValueError("candidate_csv_no_mixed_training_table")
        records = checked["candidate_records"]
        samples = receipt["request"]["candidates"]
        audit = dict(
            rows=len(records), rows_sha256=digest(samples), file_sha256=checked["file_sha256"],
            checked_unit_columns=checked["checked_unit_columns"], source_verified=False, from_training_table=True,
        )
    else:
        samples, audit = _parse(batch.features, table, content, [])
        origins = [_Origin.model_validate({k: v for k, v in row.items() if k != "values"}) for row in samples]
        records = _family_records(batch, origins)
    if table.export_format:
        audit["export_format"] = table.export_format
    audit.update(
        target=table.target.model_dump(), records=records, records_sha256=digest(records),
        scope="Declared family links across the full pool, not feature support or independent validation.",
    )
    return dict(request, candidates=[dict(sample_id=s["sample_id"], values=s["values"]) for s in samples]), audit


def _family_records(batch: GroupedRegression, origins: list[_Origin], *, mixed: bool = False) -> list[JsonDict]:
    for key in ("sample_id", "task_id", "source_sha256"):
        identity = str.lower if key == "source_sha256" else str
        seen = {identity(value) for row in batch.rows if (value := getattr(row, key))}
        for origin in origins:
            item = getattr(origin, key)
            if item is not None:
                if identity(item) in seen:
                    raise ValueError(f"candidate_csv_repeated_identity:{key}")
                seen.add(identity(item))

    # Do not let a bridge through another candidate hide contact with the test
    # partition. This is a diagnostic projection, not a change to the saved split.
    labelled = [row.model_copy(update={"split": None}) for row in batch.rows]
    groups = components([*labelled, *origins])
    if mixed:
        # Removing an unlabelled bridge must not create apparently independent folds.
        previous: dict[int, int] = {}
        for group, original in zip(groups[:len(labelled)], components(labelled), strict=True):
            if previous.setdefault(group, original) != original:
                raise ValueError("grouped_csv_candidate_bridges_labelled_families")
        if any(
            (origin.reference, origin.settings_hash) != (batch.rows[0].reference, batch.rows[0].settings_hash)
            for origin in origins if isinstance(origin, _MixedOrigin)
        ):
            raise ValueError("grouped_csv_candidate_context_mismatch")
    families: dict[int, set[str]] = {}
    parents: dict[str, set[str]] = {}
    for group, row in zip(groups[:len(labelled)], batch.rows, strict=True):
        families.setdefault(group, set()).add(row.split or "train")
        parents.setdefault(row.parent_id, set()).add(row.split or "train")
    known_rotations = all(row.rotation_group for row in batch.rows if row.split in (None, "train"))
    records = []
    for group, origin in zip(groups[len(labelled):], origins, strict=True):
        hits = families.get(group, set())
        parent = origin.parent_id
        records.append(dict(
            **origin.model_dump(), linked_partitions=sorted(hits),
            parent_scope="unknown" if parent is None else
            "training_parent" if "train" in parents.get(parent, set()) else
            "held_out_parent" if parent in parents else "unseen_parent",
            training_family_overlap=True if "train" in hits else
            False if known_rotations and parent and origin.material_id and origin.rotation_group else None,
        ))
    return records


def candidate_export(receipt: JsonDict, audit: JsonDict, offset: int) -> JsonDict:
    """Export the current prediction page only. No observed labels or implicit qualification."""
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    keys = ("sample_id", "material_id", "parent_id", "rotation_group", "task_id")
    writer.writerow([
        "csv_record_number", *keys, "source_sha256", "target", "unit", "prediction",
        "parent_scope", "training_family_overlap", "linked_partitions", "descriptor_support",
        "outside_features", "nearest_distance", "file_sha256", "model_sha256",
    ])
    for index, (row, prediction, domain) in enumerate(zip(
        audit["records"], receipt["predictions"], receipt["domain"], strict=True,
    ), offset + 2):
        if not row["sample_id"] == prediction["sample_id"] == domain["sample_id"]:
            raise ValueError("candidate_export_identity_mismatch")
        overlap = row["training_family_overlap"]
        writer.writerow([
            row.get("csv_record_number", index),
            *("id:" + row[key] if row[key] else "" for key in keys),
            "sha256:" + row["source_sha256"] if row["source_sha256"] else "",
            "target:" + receipt["target"]["name"], "unit:" + receipt["target"]["unit"], prediction["prediction"],
            row["parent_scope"], "unknown" if overlap is None else str(overlap).lower(),
            json.dumps(row["linked_partitions"]), domain["status"], json.dumps(domain["outside_features"]),
            domain["nearest_distance"], "sha256:" + audit["file_sha256"], "sha256:" + receipt["artifact_sha256"],
        ])
        if data.tell() > MAX_TABLE_BYTES:
            raise ValueError("candidate_export_too_large_use_smaller_page")
    content = data.getvalue()
    if len(content.encode()) > MAX_TABLE_BYTES:
        raise ValueError("candidate_export_too_large_use_smaller_page")
    return dict(
        format="csv", media_type="text/csv", content=content, sha256=hashlib.sha256(content.encode()).hexdigest(),
        scope="Current prediction page only. Typed text prefixes protect spreadsheet identifiers. "
              "No observations, validation, selection or submission.",
    )
