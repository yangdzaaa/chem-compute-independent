"""Expand a pinned numeric table into the ordinary grouped-regression request."""

import csv
import hashlib
import io
import math

from chem_compute_core.candidate_eligibility import QUALIFICATION_FIELDS, candidate_exclusion
from chem_compute_core.runtime_support import JsonDict
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from chem_compute_ml.grouped_regression import Column, Sample
from chem_compute_ml.matrix_regression import digest

MAX_TABLE_BYTES = 4 * 1024 * 1024
_METADATA = set(Sample.model_fields) - {"values", "label", "label_evidence"}
_REQUIRED = {"sample_id", "material_id", "parent_id"}


class GroupedCsv(BaseModel):
    """Project CSV instead of inline rows. Other response columns are never descriptors."""

    model_config = ConfigDict(strict=True, extra="forbid")
    csv_path: str = Field(min_length=1)
    expected_file_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    other_targets: list[Column] = Field(default_factory=list, max_length=32)


def _number(raw: str, field: str, line: int) -> float:
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if "_" in raw or not math.isfinite(value):
        raise ValueError(f"grouped_csv_missing_or_invalid_number:{field}:line_{line}")
    return value


def expand_csv(raw: JsonDict, table: GroupedCsv, content: bytes) -> tuple[JsonDict, JsonDict]:
    """Read every row. Do not impute labels, infer identities or drop failed observations."""
    if len(content) > MAX_TABLE_BYTES:
        raise ValueError("grouped_csv_exceeds_4_mib")
    if hashlib.sha256(content).hexdigest() != table.expected_file_sha256:
        raise ValueError("grouped_csv_digest_mismatch")
    features = TypeAdapter(list[Column]).validate_python(raw["features"])
    target = Column.model_validate(raw["target"])
    columns = [*features, target, *table.other_targets]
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
        if missing := (_REQUIRED | set(names)) - keys:
            raise ValueError(f"grouped_csv_missing_column:{min(missing)}")
        if extra := keys - reserved - set(names):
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
            samples.append(dict(
                {key: record[key] for key in keys & _METADATA},
                label=_number(record[target.name], target.name, stream.line_num),
                values=[_number(record[c.name], c.name, stream.line_num) for c in features],
            ))
    except csv.Error as exc:
        raise ValueError(f"invalid_grouped_csv:line_{stream.line_num}") from exc
    # The same selected values yield the same model request as inline data.
    # Keep the byte pin separately, including the unused response columns.
    vectors = [tuple(sample["values"]) for sample in samples]
    return dict(raw, rows=samples), dict(
        file_sha256=table.expected_file_sha256, rows=len(samples), rows_sha256=digest(samples),
        checked_unit_columns=sorted(units.keys() & keys),
        other_targets=[column.model_dump() for column in table.other_targets],
        repeated_feature_vectors=len(samples) - len(set(vectors)),
        repeated_feature_label_pairs=len(samples) - len({
            (values, sample["label"]) for values, sample in zip(vectors, samples, strict=True)
        }),
        identity_checks="Declared sample and group keys; equal numeric values do not establish shared origin.",
        source_verified=False,
    )
