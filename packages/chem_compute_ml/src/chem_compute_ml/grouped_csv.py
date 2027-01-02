"""Expand a pinned numeric table into the ordinary grouped-regression request."""

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Literal

from chem_compute_core.candidate_eligibility import QUALIFICATION_FIELDS, candidate_exclusion
from chem_compute_core.runtime_support import JsonDict
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from chem_compute_ml.candidate_eligibility import (
    ExactIdentifier,
    GroupKey,
    family_review,
    is_identifier,
)
from chem_compute_ml.grouped_regression import (
    GROUP_KEYS,
    Column,
    GroupedRegression,
    Sample,
    reporting_atomic_numbers,
    training_element_states,
)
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


class ProspectiveCsv(CsvReference):
    """At most 128 unlabelled identity rows with sample_id, element and optional group keys and selection_basis."""


class ContrastCsv(CsvReference):
    """One column per branch; the common reference and method are declarations."""

    kind: Literal["dft", "electronic_structure", "mlp", "mkm"]
    method: ExactIdentifier
    settings_hash: ExactIdentifier
    fidelity: ExactIdentifier
    reference: ExactIdentifier
    energy_kind: Literal["reaction_energy", "reaction_free_energy", "activation_energy", "activation_free_energy"]


class DescriptorCsv(CsvReference):
    """Map distinct model feature names to their literal CSV column names in one declared source."""

    source: ExactIdentifier
    columns: dict[ExactIdentifier, ExactIdentifier] = Field(min_length=1, max_length=64)


class JoinedCsv(CsvReference):
    descriptor_tables: list[DescriptorCsv] = Field(default_factory=list, max_length=8)


class AdsorptionCsv(JoinedCsv):
    """Single-metal surface rows, with a separate eV reference for each measured target."""

    kind: Literal["dft", "electronic_structure", "mlp"]
    method: ExactIdentifier
    settings_hash: ExactIdentifier
    fidelity: ExactIdentifier
    references: dict[ExactIdentifier, ExactIdentifier] = Field(min_length=1, max_length=8)


TableInput = bytes | Callable[[CsvReference], bytes]


class GroupedCsv(JoinedCsv):
    include_candidates: bool = False
    other_targets: list[Column] = Field(default_factory=list, max_length=32)


class FollowUp(BaseModel):
    """Review only: one calculation per unseen family, unit cost, no scheduling."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    objective: Literal["minimize", "maximize"] | float = Field(description="Number = nearest target in label units.")
    budget: int = Field(ge=0, le=32)
    outside: Literal["explore", "exclude"] = "exclude"
    exclude_sample_ids: list[ExactIdentifier] = Field(default_factory=list)
    require_training_context: bool = Field(
        default=False, exclude_if=lambda value: not value,
        description="Shortlist only observed training elements and, when declared, element/material-class pairs.",
    )


class CandidateCsv(JoinedCsv):
    """An unlabelled CSV pool, optionally the candidate rows of the original mixed table."""

    target: Column
    from_training_table: bool = False
    follow_up: FollowUp | None = Field(
        default=None, description="Full mixed table only. Requires compare_baselines and complete identities.",
    )
    export_format: Literal["csv"] | None = None
    review_sample_ids: list[ExactIdentifier] = Field(default_factory=list, max_length=32)
    review_only: bool = Field(default=False, description="Return only the requested IDs, in place of paging.")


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


class _DescriptorOrigin(_Origin):
    structure_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")


class ProspectiveCandidate(_DescriptorOrigin):
    """Unlabelled identities only; predeclared means reserved before seeing errors."""

    element: ExactIdentifier
    selection_basis: Literal["predeclared", "error_directed", "unknown"] = "unknown"


class _PoolOrigin(_Origin):
    material_class: GroupKey | None = Field(default=None, exclude_if=lambda v: v is None)
    element: str | None = Field(default=None, exclude_if=lambda v: v is None)
    species: str | None = Field(default=None, exclude_if=lambda v: v is None)
    structure_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda v: v is None)
    poscar_path: str | None = None
    poscar_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$", exclude_if=lambda v: v is None)
    reference: str | None = Field(default=None, exclude_if=lambda v: v is None)
    settings_hash: str | None = Field(default=None, exclude_if=lambda v: v is None)


class _MixedOrigin(_Origin):
    poscar_path: ExactIdentifier | None = Field(default=None, exclude_if=lambda value: value is None)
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


def _verify_table(table: CsvReference, content: bytes) -> None:
    if len(content) > MAX_TABLE_BYTES:
        raise ValueError("grouped_csv_exceeds_4_mib")
    if hashlib.sha256(content).hexdigest() != table.expected_file_sha256:
        raise ValueError("grouped_csv_digest_mismatch")


def metal_split_audit(table: CsvReference, content: bytes) -> JsonDict:
    """Read bare substrate identities only; do not inspect labels or modify splits."""
    _verify_table(table, content)
    stream = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    rows: list[JsonDict] = []
    symbols = reporting_atomic_numbers()
    splits: dict[str, set[str]] = defaultdict(set)
    materials: dict[str, set[str]] = defaultdict(set)
    ids: set[str] = set()
    try:
        header = next(stream, [])
        if len(set(map(str.casefold, header))) != len(header) or any(
            not key or key.strip() != key or not key.isprintable() for key in header
        ):
            raise ValueError("grouped_csv_ambiguous_header")
        if not {"formula", "facet"} <= set(header):
            raise ValueError("metal_split_requires_formula_and_facet")
        for number, values in enumerate(stream, 2):
            if number > 4097 or len(values) != len(header):
                raise ValueError(f"metal_split_invalid_record_or_limit:{number}")
            row = dict(zip(header, values, strict=True))
            sid = row.get("sample_id")
            if sid is not None:
                if not is_identifier(sid) or sid in ids:
                    raise ValueError(f"metal_split_missing_or_duplicate_sample:{number}")
                ids.add(sid)
            fields = {k: row.get(k) for k in ("sample_id", "formula", "facet", "site", "split", "material_id", "element")}
            match = re.fullmatch(r"([A-Z][a-z]?)(?:[1-9][0-9]*)?", row["formula"])
            symbol = match[1] if match and symbols.get(match[1]) else None
            issue = None
            if not symbol:
                issue = "unknown_or_nonunary_formula"
            elif row.get("element") not in (None, "", symbol):
                issue = "element_formula_conflict"
            else:
                if row.get("split") in ("train", "test", "calibration"):
                    splits[symbol].add(row["split"])
                else:
                    issue = "missing_or_unknown_split"
                if is_identifier(row.get("material_id")):
                    materials[symbol].add(row["material_id"])
            rows.append(dict(**fields, csv_record_number=number, substrate_element=symbol, issue=issue))
    except csv.Error as exc:
        raise ValueError(f"invalid_grouped_csv:line_{stream.line_num}") from exc
    if not rows:
        raise ValueError("empty_grouped_csv")
    overlap = {k: sorted(v) for k, v in splits.items() if len(v) > 1}
    by_split = {part: sorted(k for k, parts in splits.items() if part in parts)
                for part in ("train", "calibration", "test")}
    incomplete = not by_split["train"] or not by_split["test"] or any(r["issue"] for r in rows)
    return dict(
        file_sha256=table.expected_file_sha256, records=rows, elements_by_split=by_split,
        split_overlap=overlap, fragmented_material_ids={k: sorted(v) for k, v in materials.items() if len(v) > 1},
        status="overlap" if overlap else "incomplete" if incomplete else "no_element_overlap",
        scope="Unary bare formulas only; not evidence of metallicity or an independent test. Resolve flagged "
              "records first. In a new table use one material_id per element across all facets and sites, "
              "preserve parent links, and reserve entire predeclared test elements before refitting. "
              "Never reuse an exposed holdout as blind validation. No split changes or label review.",
    )


def _parse(
    features: list[Column], table: CsvReference, content: bytes, targets: list[Column],
    formula_inputs: set[str] | None = None,
) -> tuple[list[JsonDict], JsonDict]:
    """Read every row. Do not impute labels, infer identities or drop failed observations."""
    _verify_table(table, content)
    mixed = isinstance(table, GroupedCsv) and table.include_candidates
    pool = not targets
    paired = isinstance(table, (ContrastCsv, AdsorptionCsv))
    metadata = set(_Origin.model_fields) if pool else _METADATA
    if paired:
        metadata = set(_Origin.model_fields) | {
            "split", "element", "site", "facet", "conditions", "stoichiometric_basis",
        }
    if mixed:
        metadata = metadata | {"poscar_path"}
    if isinstance(table, DescriptorCsv):
        metadata = set(_DescriptorOrigin.model_fields)
    if isinstance(table, CandidateCsv):
        metadata = set(_PoolOrigin.model_fields)
    if isinstance(table, ProspectiveCsv):
        metadata = set(ProspectiveCandidate.model_fields)
    columns = [*features, *targets]
    names = [column.name for column in columns]
    units = {f"{column.name}_unit": column.unit for column in columns}
    declared = {f"{c.name}_source": c.source for c in columns} if isinstance(table, DescriptorCsv) else {}
    recipes = {f"{c.name}_recipe_sha256": c.descriptor_recipe_sha256 for c in features if c.descriptor_recipe_sha256}
    reserved = _METADATA | QUALIFICATION_FIELDS | set(units) | set(declared) | set(recipes)
    if mixed:
        reserved.add("poscar_path")
    if paired or isinstance(table, CandidateCsv):
        reserved |= metadata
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
        if isinstance(table, ProspectiveCsv):
            required = {"sample_id", "element"}
        # A pinned side table can declare group membership. Require every
        # training key after the exact, one-to-one sample join instead.
        if isinstance(table, GroupedCsv) and table.descriptor_tables:
            required = {"sample_id"}
        if mixed:
            required = required | {"split", *units}
        if paired:
            required = metadata | set(units)
        # Inspection-only exports deliberately omit recipe hashes. Report
        # the source restriction before suggesting the user supply columns.
        column_error = None
        if missing := (required | set(names) | set(recipes)) - keys:
            field = min(missing)
            column_error = f"grouped_csv_missing_column:{field}"
            if formula_inputs is not None and field != "sample_id":
                owner = field
                if field in units:
                    owner = field.removesuffix("_unit")
                elif field in recipes:
                    owner = field.removesuffix("_recipe_sha256")
                purpose = "formula_and_domain" if owner in formula_inputs else "domain_only"
                column_error += f":required_for_{purpose}"
        elif extra := keys - metadata - QUALIFICATION_FIELDS - set(units) - set(names) - set(declared) - set(recipes):
            column_error = f"grouped_csv_undeclared_column:{min(extra)}"
        limit = 128 if isinstance(table, ProspectiveCsv) else 4096
        for row in stream:
            if len(samples) >= limit:
                raise ValueError(f"grouped_csv_exceeds_{limit}_rows")
            if len(row) != len(header):
                raise ValueError(f"grouped_csv_width_mismatch:line_{stream.line_num}")
            record = dict(zip(header, row, strict=True))
            held = record.get("split") in ("test", "calibration")
            if reason := candidate_exclusion(record, csv=True, allow_holdout=held):
                raise ValueError(f"grouped_csv_ineligible:{reason}:line_{stream.line_num}")
            if column_error:
                raise ValueError(column_error)
            for name in units.keys() & keys:
                if record[name] != units[name]:
                    raise ValueError(f"grouped_csv_unit_mismatch:{name}:line_{stream.line_num}")
            for name, recipe in recipes.items():
                if record[name] != recipe:
                    raise ValueError(f"descriptor_recipe_mismatch:{name}:line_{stream.line_num}")
            for name in declared.keys() & keys:
                if record[name] != declared[name]:
                    raise ValueError(f"descriptor_source_mismatch:{name}:line_{stream.line_num}")
            candidate = mixed and record["split"] == "candidate"
            if candidate and record[targets[0].name] != "":
                raise ValueError(f"grouped_csv_labelled_candidate:line_{stream.line_num}")
            fields: JsonDict = {key: record[key] for key in keys & metadata if not pool or record[key] != ""}
            if paired:
                fields["labels"] = {
                    c.name: _number(record[c.name], c.name, stream.line_num)
                    for c in targets if record[c.name] != ""
                }
            if mixed and (candidate or fields.get("split") == ""):
                fields.pop("split")
            if candidate:
                fields = {k: v for k, v in fields.items() if v != ""}
            elif not pool and not paired:
                # A labelled row may retain its path after feedback. The model
                # consumes the structural identity, never the path as a feature.
                if mixed:
                    fields.pop("poscar_path", None)
                fields["label"] = _number(record[targets[0].name], targets[0].name, stream.line_num)
            samples.append(dict(
                fields,
                values=[_number(record[c.name], c.name, stream.line_num) for c in features],
            ))
    except csv.Error as exc:
        raise ValueError(f"invalid_grouped_csv:line_{stream.line_num}") from exc
    if not samples:
        raise ValueError(column_error or "empty_grouped_csv")
    return samples, dict(
        file_sha256=table.expected_file_sha256, rows=len(samples), rows_sha256=digest(samples),
        checked_unit_columns=sorted(units.keys() & keys), source_verified=False,
        **({"checked_recipe_columns": sorted(recipes)} if recipes else {}),
        **({"checked_source_columns": sorted(declared.keys() & keys)} if declared else {}),
    )


def _joined_rows(
    features: list[Column], table: JoinedCsv, content: TableInput, targets: list[Column],
    formula_inputs: set[str] | None = None,
) -> tuple[list[JsonDict], JsonDict]:
    """Join by literal sample keys, never file order. Keep the primary table's groups and split."""
    primary = content(table) if callable(content) else content
    if not table.descriptor_tables:
        return _parse(features, table, primary, targets, formula_inputs)
    if not callable(content):
        raise ValueError("descriptor_table_reader_required")
    aliases = [name for src in table.descriptor_tables for name in src.columns]
    by_name = {col.name: col for col in features}
    if len(set(aliases)) != len(aliases) or not set(aliases) <= by_name.keys():
        raise ValueError("descriptor_table_unknown_or_duplicate_feature")
    if set(a.casefold() for a in aliases) & {c.name.casefold() for c in targets}:
        raise ValueError("grouped_csv_ambiguous_column_role")
    base = [col for col in features if col.name not in aliases]
    rows, audit = _parse(base, table, primary, targets, formula_inputs)
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("descriptor_duplicate_primary_sample")
    names = [col.name for col in base]
    values = [dict(zip(names, row["values"], strict=True)) for row in rows]
    owners = {row["source_sha256"].lower(): row["sample_id"] for row in rows if row.get("source_sha256")}
    tasks: dict[tuple[str, str], str] = {}
    audit["descriptor_tables"] = []
    for src in table.descriptor_tables:
        selected = [by_name[name] for name in src.columns]
        if any(col.source != src.source for col in selected):
            raise ValueError("descriptor_table_source_mismatch:" + src.source)
        physical = [c.model_copy(update={"name": src.columns[c.name]}) for c in selected]
        try:
            needed = None if formula_inputs is None else {
                physical_name for name, physical_name in src.columns.items() if name in formula_inputs
            }
            observations, checked = _parse(physical, src, content(src), [], needed)
        except ValueError as exc:
            raise ValueError(f"descriptor_table:{src.source}:{exc}") from exc
        index: dict[str, tuple[int, JsonDict]] = {}
        for number, item in enumerate(observations, 2):
            origin = _DescriptorOrigin.model_validate({k: v for k, v in item.items() if k != "values"})
            key = origin.sample_id
            if key in index:
                raise ValueError(f"descriptor_duplicate_sample:{src.source}:{key}")
            if origin.task_id and tasks.setdefault((src.source, origin.task_id), key) != key:
                raise ValueError(f"descriptor_repeated_task:{src.source}:{key}")
            if origin.source_sha256 and owners.setdefault(origin.source_sha256.lower(), key) != key:
                raise ValueError(f"descriptor_repeated_source:{src.source}:{key}")
            if origin.source_sha256:
                # Preserve declared per-observation evidence, not a digest
                # of the whole CSV, task names or inferred value matches.
                by_source = audit.setdefault("descriptor_source_owners", {})
                by_source.setdefault(src.source, {})[origin.source_sha256.lower()] = key
            index[key] = number, item
        if missing := set(ids) - index.keys():
            raise ValueError(f"descriptor_missing_sample:{src.source}:{min(missing)}:count={len(missing)}")
        if extra := index.keys() - set(ids):
            raise ValueError(f"descriptor_extra_sample:{src.source}:{min(extra)}:count={len(extra)}")
        for row, vector in zip(rows, values, strict=True):
            key = row["sample_id"]
            _, item = index[key]
            for group in GROUP_KEYS:
                if group in item and row.setdefault(group, item[group]) != item[group]:
                    raise ValueError(f"descriptor_group_mismatch:{src.source}:{key}:{group}")
            structure = item.get("structure_sha256")
            if structure and row.setdefault("structure_sha256", structure) != structure:
                raise ValueError(f"descriptor_structure_key_conflict:{src.source}:{key}")
            vector.update(zip(src.columns, item["values"], strict=True))
        audit["descriptor_tables"].append(dict(
            **checked, source=src.source, columns=src.columns, units={c.name: c.unit for c in selected},
            record_numbers_in_primary_order=[index[key][0] for key in ids],
        ))
    for row, vector in zip(rows, values, strict=True):
        if targets and (absent := _REQUIRED - row.keys()):
            raise ValueError(f"grouped_csv_missing_column:{min(absent)}:sample:{row['sample_id']}")
        row["values"] = [vector[c.name] for c in features]
    audit["rows_sha256"] = digest(rows)
    return rows, audit


def expand_csv(
    raw: JsonDict, table: GroupedCsv, content: TableInput, *, prior_audit: JsonDict | None = None,
) -> tuple[JsonDict, JsonDict]:
    features = TypeAdapter(list[Column]).validate_python(raw["features"])
    target = Column.model_validate(raw["target"])
    samples, audit = _joined_rows(features, table, content, [target, *table.other_targets])
    # Older receipts retained only file-level pins. Reproduce their exact
    # audit for parity/explanation without upgrading the saved evidence.
    if prior_audit is not None and "descriptor_source_owners" not in prior_audit:
        audit.pop("descriptor_source_owners", None)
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
    receipt: JsonDict, table: JoinedCsv, content: TableInput,
) -> JsonDict:
    """Validate both labelled and candidate rows against the stored request and audit."""
    audit = receipt.get("table_audit")
    if not isinstance(audit, dict) or audit.get("file_sha256") != table.expected_file_sha256:
        raise ValueError("parity_source_table_mismatch")
    source = GroupedCsv(
        csv_path=table.csv_path, expected_file_sha256=table.expected_file_sha256,
        other_targets=[Column.model_validate(c) for c in audit["other_targets"]],
        include_candidates="candidate_records" in audit, descriptor_tables=table.descriptor_tables,
    )
    raw = receipt["request"]
    expanded, checked = expand_csv(raw, source, content, prior_audit=audit)
    if checked != audit or GroupedRegression.model_validate(expanded) != GroupedRegression.model_validate(raw):
        raise ValueError("parity_source_records_mismatch")
    return checked


def _formula_columns(batch: GroupedRegression, artifact: JsonDict) -> JsonDict:
    """Project the frozen symbol order; no substitution or evaluation of expression text."""
    if (
        artifact.get("format") not in ("grouped_sissopp_formula_v1", "grouped_pysr_formula_v1")
        or artifact.get("matrix_spec") is not None
    ):
        return {}
    columns = {c.name: dict(request_index=i, **c.model_dump()) for i, c in enumerate(batch.features)}
    selected = artifact["selected_features"]
    if not selected or any(name not in columns for name in selected):
        raise ValueError("invalid_native_selected_features")
    used = set()
    pending = [artifact["symbolic"]["formula"]]
    while pending:
        node = pending.pop()
        if isinstance(node, list) and node:
            if node[0] == "column" and len(node) == 2 and type(node[1]) is int:
                used.add(node[1])
            pending.extend(node[1:])
    return {f"x{i}": dict(columns[name], used_in_formula=i in used) for i, name in enumerate(selected)}


def _descriptor_replay(
    batch: GroupedRegression, receipt: JsonDict, sources: dict[str, dict[str, str]],
) -> dict[str, set[str]]:
    """Intersect exact source pins within one declared method, not across engines."""
    replay: dict[str, set[str]] = {}
    if not sources or not (saved := receipt.get("table_audit")):
        return replay
    if not isinstance(saved, dict):
        raise ValueError("invalid_saved_table_audit")
    previous = TypeAdapter(dict[str, dict[str, str]]).validate_python(saved.get("descriptor_source_owners", {}))
    # Exclude unlabelled records from a mixed table.
    known = {row.sample_id for row in batch.rows}
    for source, owners in sources.items():
        original = previous.get(source, {})
        for sha, alias in owners.items():
            if (owner := original.get(sha)) in known:
                replay.setdefault(alias, set()).add(owner)
    return replay


def expand_pool(
    request: JsonDict, batch: GroupedRegression, table: CandidateCsv, content: TableInput, receipt: JsonDict,
    resolve_poscar: Callable[[str, str], JsonDict] | None = None,
) -> tuple[JsonDict, JsonDict]:
    """Audit the complete pool before paging. Do not treat it as an electronic matrix."""
    if request.get("acquisition") is not None or request.get("screen") is not None:
        raise ValueError("candidate_csv_prediction_only")
    if table.review_only and (not table.review_sample_ids or request.get("page_size") is not None):
        raise ValueError("candidate_csv_review_only_requires_ids_instead_of_paging")
    aliases = _formula_columns(batch, receipt["artifact"])
    if (table.from_training_table or aliases) and "features" not in request:
        request = dict(request, features=receipt["request"]["features"])
    if table.target != batch.target or TypeAdapter(list[Column]).validate_python(request["features"]) != batch.features:
        raise ValueError("candidate_csv_feature_or_target_mismatch")
    structures: dict[str, JsonDict] = {}
    checked_count = 0
    review_bytes = 0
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
        if "descriptor_tables" in checked:
            audit["descriptor_tables"] = checked["descriptor_tables"]
    else:
        needed = {c["name"] for c in aliases.values() if c["used_in_formula"]} if aliases else None
        samples, audit = _joined_rows(batch.features, table, content, [], needed)
        origins = [_PoolOrigin.model_validate({k: v for k, v in row.items() if k != "values"}) for row in samples]
        links: dict[str, str] = {}
        for origin in origins:
            if (origin.reference or origin.settings_hash) and (
                not (origin.reference and origin.settings_hash)
                or dict(reference=origin.reference, settings_hash=origin.settings_hash) != receipt["artifact"].get("label_context")
            ):
                raise ValueError("candidate_csv_context_mismatch:" + origin.sample_id)
            if origin.poscar_path or origin.poscar_sha256:
                if not (origin.poscar_path and origin.poscar_sha256 and resolve_poscar):
                    raise ValueError("candidate_csv_poscar_pair_required:" + origin.sample_id)
                structure = resolve_poscar(origin.poscar_path, origin.poscar_sha256)
                if origin.structure_sha256 and origin.structure_sha256 not in (
                    origin.poscar_sha256, structure["structure_fingerprint"],
                ):
                    raise ValueError("candidate_csv_poscar_identity_mismatch:" + origin.sample_id)
                checked_count += 1
                if origin.sample_id in table.review_sample_ids:
                    # Repeated attachments share one parsed snapshot, but are
                    # serialized once per displayed record. Bound both costs.
                    review_bytes += len(json.dumps(structure).encode())
                    if review_bytes > 128_000_000:
                        raise ValueError("candidate_poscar_review_too_large_reduce_ids")
                    structures[origin.sample_id] = structure
                links[origin.poscar_sha256] = structure["structure_fingerprint"]
        replay = _descriptor_replay(batch, receipt, audit.pop("descriptor_source_owners", {}))
        records = _family_records(batch, list(origins), geometry=links, replay=replay)
    if table.follow_up:
        if not table.from_training_table or table.review_only or request.get("page_size") or request.get("compact"):
            raise ValueError("follow_up_requires_full_mixed_training_table")
        if not batch.compare_baselines or not receipt["artifact"].get("group_identity_complete"):
            raise ValueError("follow_up_requires_compare_baselines_and_complete_training_identities")
        audit["follow_up"] = _follow_up(table.follow_up, records, receipt["artifact"])
    if aliases:
        audit["formula_columns"] = aliases
    if sources := audit.get("descriptor_tables"):
        # Equal numeric vectors do not make resolved structures or source
        # bindings interchangeable between cached predictions or pages.
        binding = [audit["file_sha256"], sources]
        if any("replayed_descriptor_samples" in r for r in records):
            binding.append(digest(records))
        audit["joined_input_sha256"] = digest(binding)
    # Project after validating the archived mixed-table audit: don't change
    # its stored rows, or mistake a declared key for verified POSCAR bytes.
    _project_support(records, batch)
    audit["training_context_summary"] = dict(
        counts=dict(Counter(r["training_context"]["status"] for r in records)),
        scope="Complete CSV pool. Counts connected training groups for each declared element and, where "
              "supplied, the joint material class. Numeric support and interval availability are separate. "
              "Neither an observed context nor a within-range prediction establishes transfer accuracy.",
    )
    if checked_count:
        audit["checked_poscars"] = checked_count
    if table.review_only:
        audit["review_only"] = True
    if table.review_sample_ids:
        audit["review_features"] = receipt["request"]["features"]
        audit["review"] = _review(table.review_sample_ids, batch, receipt["artifact"], samples, records, structures)
        audit["review_scope"] = (
            "Requested IDs across the full CSV. Distance uses the fitted feature support metric. "
            "Training label references only, not a validation or a selection. POSCAR identity does not verify descriptors."
        )
    if table.export_format:
        audit["export_format"] = table.export_format
    audit.update(
        target=table.target.model_dump(), records=records, records_sha256=digest(records),
        scope="Declared family links across the full pool, not feature support or independent validation."
              + (_CLASS_SCOPE if batch.leave_out_by == "material_class" else ""),
    )
    return dict(request, candidates=[dict(sample_id=s["sample_id"], values=s["values"]) for s in samples]), audit


_CLASS_SCOPE = (
    " Declared material class in the original split, separate from feature range. "
    "Unseen means absent from all partitions; unknown means not supplied. "
    "Intervals do not guarantee coverage for new classes."
)


def _project_support(records: list[JsonDict], batch: GroupedRegression) -> None:

    partitions: dict[str, set[str]] = {}
    training = [r for r in batch.rows if r.split in (None, "train")]
    elements = {r.element for r in training}
    states = training_element_states(elements)
    families = {r.material_class for r in training}
    # A missing class must not earn support denied to a declared class in the same pool.
    use_class = families != {None} or any(r.get("material_class") is not None for r in records)
    complete = all(is_identifier(name) for name in families)
    paired = complete and all(states.get(e) == "seen" for e in elements)
    support: dict[tuple[str | None, str | None], set[int]] = defaultdict(set)
    for row, group in zip(training, components(training), strict=True):
        support[row.element, row.material_class].add(group)
    # The validated leave-class-out split binds each class to one partition.
    # Compare only the class names, never held-out labels or descriptors.
    classes = {}
    for row in batch.rows:
        if batch.leave_out_by == "material_class" and row.material_class:
            classes[row.material_class] = row.split or "train"
        if row.structure_sha256:
            partitions.setdefault(row.structure_sha256, set()).add(row.split or "train")
    for record in records:
        if batch.leave_out_by == "material_class":
            name = record.get("material_class")
            record["material_class_partition"] = classes.get(name, "unseen") if is_identifier(name) else "unknown"
        structure = record.get("structure_sha256")
        if structure and structure in partitions:
            record.setdefault("structure_partitions", sorted(partitions[structure]))
        element = record.get("element")
        state = states.get(element, "unknown")
        if element or record.get("species"):
            record["training_element_status"] = state
        name = record.get("material_class")
        class_state = "not_declared"
        if use_class:
            class_state = "unknown"
            if is_identifier(name):
                if name in families:
                    class_state = "seen"
                elif complete:
                    class_state = "unseen"
        reasons = []
        if state != "seen":
            reasons.append("training_element_" + state)
        if use_class and class_state != "seen":
            reasons.append("training_material_class_" + class_state)
        matches = len(support.get((element, name), set())) if not reasons else 0
        if not reasons and not matches:
            reasons.append("training_element_class_pair_" + ("unseen" if paired else "unknown"))
        record["training_context"] = dict(
            element=state, material_class=class_state, matching_groups=matches, reasons=reasons,
            status="observed" if matches else "unseen" if any(r.endswith("_unseen") for r in reasons) else "unknown",
        )


def _review(
    ids: list[str], batch: GroupedRegression, artifact: JsonDict,
    samples: list[JsonDict], records: list[JsonDict], structures: dict[str, JsonDict],
) -> list[JsonDict]:
    import numpy as np

    index = {row["sample_id"]: i for i, row in enumerate(samples)}
    if len(set(ids)) != len(ids) or not set(ids) <= index.keys():
        raise ValueError("candidate_csv_invalid_review_sample_ids")
    train = [r for r in batch.rows if r.split in (None, "train")]
    domain = artifact.get("feature_domain", {})
    median = float(np.median([r.label for r in train]))
    if domain.get("status") == "available":
        matrix = (np.asarray([r.values for r in train]) - domain["center"]) / domain["scale"]
        if not np.array_equal(np.unique(matrix, axis=0), domain["reference"]):
            raise ValueError("candidate_review_training_reference_mismatch")
    result = []
    for key in ids:
        i = index[key]
        values = samples[i]["values"]
        item: JsonDict = dict(
            sample_id=key, csv_record_number=records[i].get("csv_record_number", i + 2),
            values=values, structure=structures.get(key), training_median=median,
            nearest_distance=None, nearest_training=[], distance_status=domain.get("status", "unavailable"),
        )
        if domain.get("status") == "available":
            scaled = (np.asarray(values) - domain["center"]) / domain["scale"]
            distances = np.linalg.norm(matrix - scaled, axis=1)
            nearest = np.flatnonzero(distances == distances.min())
            item.update(
                nearest_distance=float(distances.min()), tied_count=len(nearest),
                nearest_training=[train[int(j)].model_dump(exclude_none=True) for j in nearest[:5]],
            )
        result.append(item)
    return result


def _family_records(
    batch: GroupedRegression, origins: list[_Origin], *, mixed: bool = False, geometry: dict[str, str] | None = None,
    replay: dict[str, set[str]] | None = None,
) -> list[JsonDict]:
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
    # Electronic matrices retain the original POSCAR digest; static XML labels
    # retain the geometry key. Join them only through an actual checked file.
    geometry = geometry or {}
    links = {
        origin.sample_id: geometry[origin.poscar_sha256]
        for origin in origins if isinstance(origin, _PoolOrigin) and origin.poscar_sha256
    }
    partitions: dict[str, set[str]] = {}
    for row in batch.rows:
        if row.structure_sha256:
            structure = geometry.get(row.structure_sha256, row.structure_sha256)
            links[row.sample_id] = structure
            partitions.setdefault(structure, set()).add(row.split or "train")
    groups = components([*labelled, *origins], structure_links=links)
    if replay:
        from scipy.cluster.hierarchy import DisjointSet

        # Extend the existing components, including any transitive links
        # through other candidates, without changing the original split.
        joined = DisjointSet(groups)
        keys = [r.sample_id for r in labelled] + [origin.sample_id for origin in origins]
        by_id = dict(zip(keys, groups, strict=True))
        for alias, prior in replay.items():
            for owner in prior:
                joined.merge(by_id[alias], by_id[owner])
        groups = [joined[g] for g in groups]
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
            **origin.model_dump(exclude=set() if mixed else {"poscar_path"}), linked_partitions=sorted(hits),
            parent_scope="unknown" if parent is None else
            "training_parent" if "train" in parents.get(parent, set()) else
            "held_out_parent" if parent in parents else "unseen_parent",
            training_family_overlap=True if "train" in hits else
            False if known_rotations and parent and origin.material_id and origin.rotation_group else None,
        ))
        if isinstance(origin, ProspectiveCandidate):
            # Different candidates may be connected only through a labelled row.
            records[-1]["_review_component"] = group
        if replay and origin.sample_id in replay:
            records[-1]["replayed_descriptor_samples"] = sorted(replay[origin.sample_id])
        if fingerprint := links.get(origin.sample_id):
            records[-1].update(structure_fingerprint=fingerprint, structure_partitions=sorted(partitions.get(fingerprint, set())))
    return records


def prospective_csv_review(batch: GroupedRegression, table: ProspectiveCsv, content: bytes) -> JsonDict:
    rows, _ = _parse([], table, content, [])
    review = prospective_review(batch, [
        ProspectiveCandidate.model_validate({k: v for k, v in row.items() if k != "values"}) for row in rows
    ])
    for number, record in enumerate(review["records"], 2):
        record["csv_record_number"] = number
    return dict(review, file_sha256=table.expected_file_sha256, source_verified=False)


def prospective_review(batch: GroupedRegression, candidates: list[ProspectiveCandidate]) -> JsonDict:
    """Project new identities against every archived partition, never just the worst fold."""
    if set(r.sample_id for r in batch.candidates) & {c.sample_id for c in candidates}:
        raise ValueError("prospective_sample_already_in_prediction_pool")
    records = _family_records(batch, list(candidates))
    partitions: dict[str | None, set[str]] = defaultdict(set)
    for row in batch.rows:
        partitions[row.element].add(row.split or "train")
    states = training_element_states(partitions)
    complete = all(is_identifier(getattr(r, k)) for r in batch.rows for k in GROUP_KEYS)
    groups = [record.pop("_review_component") for record in records]
    members: dict[int, list[ProspectiveCandidate]] = defaultdict(list)
    for group, candidate in zip(groups, candidates, strict=True):
        members[group].append(candidate)
    # A companion site must not turn a directed challenge into a blind validation group.
    directed = {c.element for c in candidates if c.selection_basis != "predeclared"}
    for index, record in enumerate(records):
        family = members[groups[index]]
        basis = record["selection_basis"]
        element = record["element"]
        status = states.get(element, "unknown")
        if record["linked_partitions"]:
            purpose = "linked_family_diagnostic_only"
        elif not complete or not all(is_identifier(getattr(c, k)) for c in family for k in GROUP_KEYS):
            purpose = "incomplete_family_identity"
        elif len({c.element for c in family}) > 1:
            purpose = "conflicting_family_elements"
        elif basis == "error_directed":
            purpose = "directed_challenge_only"
        elif element in directed or status == "unknown":
            purpose = "unresolved_selection_or_element"
        elif status == "seen":
            purpose = "review_new_parent_same_element"
        else:
            purpose = "review_new_element_reservation"
        record.update(
            candidate_family=min(c.sample_id for c in family), archived_element=status,
            element_partitions=sorted(partitions.get(element, set())), purpose=purpose,
        )
    return dict(
        records=records, independent_validation=False,
        scope="Identity review only against all archived labelled partitions (OOF rows belong to train). "
              "Count candidate families including links through archived rows, not sites. A family key is not "
              "a recommended pose. Predeclaration and IDs are not verified. "
              "Freeze genuinely untouched groups before selection; never recycle a targeted challenge as a blind test. "
              "Check geometry, target, method and reference separately. No prediction, split change or selection.",
    )


def _follow_up(options: FollowUp, records: list[JsonDict], artifact: JsonDict) -> JsonDict:
    """Project the saved all-pool graph, not just the best prediction or a page."""
    origins = [_MixedOrigin.model_validate({k: row.get(k) for k in _MixedOrigin.model_fields}) for row in records]
    if not set(options.exclude_sample_ids) <= {row.sample_id for row in origins}:
        raise ValueError("follow_up_unknown_exclusion")
    groups = components(origins)
    blocked = set()
    axis = artifact["leave_out_by"]
    categories: dict[int, str] = {}
    for row, record, group in zip(origins, records, groups, strict=True):
        if not all(is_identifier(value) for value in (row.rotation_group, row.source_sha256, row.task_id)):
            raise ValueError("follow_up_requires_complete_candidate_identities")
        if record["linked_partitions"] or row.sample_id in options.exclude_sample_ids:
            blocked.add(group)
        if axis:
            value = getattr(row, axis)
            if (not is_identifier(value) or value in artifact["held_out_categories"]
                    or categories.setdefault(group, value) != value):
                blocked.add(group)
    eligible = {r.sample_id: g for r, g in zip(origins, groups, strict=True) if g not in blocked}
    return dict(options=options.model_dump(), eligible=eligible)


def _shortlist(report: JsonDict, audit: JsonDict, *, show_order: bool = False) -> JsonDict:
    plan = audit["follow_up"]
    options = plan["options"]
    objective, budget = options["objective"], options["budget"]
    families = plan["eligible"]
    rows = {row["sample_id"]: row for row in audit["records"]}
    domains = {row["sample_id"]: row["status"] for row in report["domain"]}
    ranks = []
    skipped = []
    for prediction in report["predictions"]:
        key, value = prediction["sample_id"], prediction["prediction"]
        if key not in families or (options["outside"] == "exclude" and domains[key] != "inside"):
            continue
        if options.get("require_training_context") and rows[key]["training_context"]["status"] != "observed":
            skipped.append(key)
            continue
        if objective == "minimize":
            score = value
        elif objective == "maximize":
            score = -value
        else:
            score = abs(value - objective)
        if not math.isfinite(score):
            raise ValueError("follow_up_nonfinite_score")
        ranks.append((score, key, value))
    ranks.sort()
    status, keys = family_review(
        report["model_driven_expansion"], budget, (key for _, key, _ in ranks), families,
    )
    values = {key: value for _, key, value in ranks}
    selected = []
    for key in keys:
        row = rows[key]
        selected.append(dict(sample_id=key, parent_id=row["parent_id"], prediction=values[key], domain=domains[key],
                             csv_record_number=row["csv_record_number"],
                             **{name: row.get(name) for name in (
                                 "material_id", "task_id", "source_sha256", "structure_sha256", "poscar_path", "element",
                             )}))
    criterion = "Observed training context required." if options.get("require_training_context") else "Numeric domain only."
    result = dict(
        artifact_sha256=report["artifact_sha256"],
        pool_sha256=audit.get("joined_input_sha256", audit["file_sha256"]),
        **options, status=status, eligible_families=len({families[k] for _, k, _ in ranks}), selected=selected,
        review_sample_ids=[row["sample_id"] for row in selected],
        scope=f"One job per unseen connected family. Objective score then ID. {criterion} "
              "Independent checks required. Not a reservation, submission or validated ranking.",
    )
    if show_order:
        result["prediction_order"] = [
            dict(sample_id=k, prediction=value, domain=domains[k], parent_id=rows[k]["parent_id"])
            for _, k, value in ranks
        ]
    audit["training_context_summary"].update(
        excluded_by_context=skipped,
        selected={row["sample_id"]: rows[row["sample_id"]]["training_context"] for row in selected},
    )
    return dict(result, plan_sha256=digest(result))


def candidate_view(receipt: JsonDict, audit: JsonDict, offset: int) -> JsonDict:
    """Project a checked full-pool result without changing the prediction or cache identity."""
    if "follow_up" in audit:
        audit["follow_up"] = _shortlist(receipt, audit)
    pool_records = audit["records"]
    if audit.get("review_only"):
        ids = [item["sample_id"] for item in audit["review"]]
        records = {row["sample_id"]: row for row in audit["records"]}
        audit["records"] = [
            dict(records[item["sample_id"]], csv_record_number=item["csv_record_number"])
            for item in audit["review"]
        ]
        receipt = receipt.copy()
        for key in ("predictions", "domain", "local_attribution"):
            if key in receipt:
                by_id = {row["sample_id"]: row for row in receipt[key]}
                receipt[key] = [by_id[k] for k in ids if key != "local_attribution" or k in by_id]
        audit["view_scope"] = (
            "Only requested IDs, in requested order. Counts, domain summaries and prediction/record digests "
            "describe the complete candidate pool, not the displayed subset."
        )
    else:
        audit["records"] = audit["records"][offset:offset + len(receipt["predictions"])]
    if "domain_summary" in receipt and audit.get("descriptor_tables") and ("page" in receipt or audit.get("review_only")):
        # Project only after computing the complete joined-input digest.
        # Mixed tables include labelled records between candidate positions.
        primary = {row.get("csv_record_number", i) for i, row in enumerate(audit["records"], offset + 2)}
        primary.update(item["csv_record_number"] for item in audit.get("review", []))
        for source in audit["descriptor_tables"]:
            positions = source.pop("record_numbers_in_primary_order")
            source["record_numbers_by_primary_record"] = {str(n): positions[n - 2] for n in sorted(primary)}
    if audit.get("export_format"):
        audit["export"] = candidate_export(receipt, audit, offset, pool_records)
        if "domain_summary" in receipt:  # compact: discard row arrays only after the checked export.
            audit["export"]["rows"] = len(audit.pop("records"))
            receipt = {k: v for k, v in receipt.items() if k not in ("domain", "predictions")}
    return dict(receipt, candidate_table=audit)


def candidate_export(receipt: JsonDict, audit: JsonDict, offset: int, pool_records: list[JsonDict]) -> JsonDict:
    """Export the current prediction page only. No observed labels or implicit qualification."""
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    keys: tuple[str, ...] = ("sample_id", "material_id", "parent_id", "rotation_group", "task_id")
    class_split = "material_class_partition" in pool_records[0]
    if class_split or any(row.get("material_class") for row in pool_records):
        keys = (*keys, "material_class")
    joined = audit.get("joined_input_sha256")
    structural = ["poscar_sha256", "structure_fingerprint"] if audit.get("checked_poscars") else []
    # Optional metadata may first appear on a later page. Keep columns
    # identical to an unpaged export even when this slice has only blanks.
    if any(row.get("structure_sha256") for row in pool_records):
        structural.append("structure_sha256")
    context = any("training_element_status" in row for row in pool_records)
    # Explicit supported_only decisions may use separately supplied contexts.
    # Keep them when compact mode removes predictions; don't expose the
    # default diagnostic bounds as supported candidate intervals.
    intervals = any("interval_evidence" in row for row in receipt["predictions"])
    diagnostic = not intervals and any("lower" in row for row in receipt["predictions"])
    show_status = context or intervals or diagnostic
    writer.writerow([
        "csv_record_number", *keys, *(["material_class_partition"] if class_split else []),
        "source_sha256", "target", "unit", "prediction",
        "parent_scope", "training_family_overlap", "linked_partitions", "descriptor_support",
        "training_context_status", "training_material_class_status", "matching_training_groups", "training_context_reasons",
        "outside_features", "nearest_distance", "file_sha256", "model_sha256",
        *(["joined_input_sha256"] if joined else []), *structural,
        *(["element", "species", "training_element_status"] if context else []),
        *(["interval_status", "interval_reasons"] if show_status else []),
        *(["interval_nominal", "interval_lower", "interval_upper"] if intervals else []),
    ])
    for index, (row, prediction, domain) in enumerate(zip(
        audit["records"], receipt["predictions"], receipt["domain"], strict=True,
    ), offset + 2):
        if not row["sample_id"] == prediction["sample_id"] == domain["sample_id"]:
            raise ValueError("candidate_export_identity_mismatch")
        overlap = row["training_family_overlap"]
        evidence = prediction.get("interval_evidence", {})
        writer.writerow([
            row.get("csv_record_number", index),
            *("id:" + row[key] if row.get(key) else "" for key in keys),
            *([row["material_class_partition"]] if class_split else []),
            "sha256:" + row["source_sha256"] if row["source_sha256"] else "",
            "target:" + receipt["target"]["name"], "unit:" + receipt["target"]["unit"], prediction["prediction"],
            row["parent_scope"], "unknown" if overlap is None else str(overlap).lower(),
            json.dumps(row["linked_partitions"]), domain["status"],
            row["training_context"]["status"], row["training_context"]["material_class"],
            row["training_context"]["matching_groups"], json.dumps(row["training_context"]["reasons"]),
            json.dumps(domain["outside_features"]),
            domain["nearest_distance"], "sha256:" + audit["file_sha256"], "sha256:" + receipt["artifact_sha256"],
            *(["sha256:" + joined] if joined else []),
            *("sha256:" + row[k] if row.get(k) else "" for k in structural),
            *([
                *("id:" + row[k] if row.get(k) else "" for k in ("element", "species")),
                row.get("training_element_status", "unknown"),
            ] if context else []),
            *([evidence.get("status", "diagnostic_only" if diagnostic else "not_assessed"), json.dumps(evidence.get("reasons", []))]
              if show_status else []),
            *([receipt["calibration"].get("nominal"), prediction.get("lower"), prediction.get("upper")]
              if intervals else []),
        ])
        if data.tell() > MAX_TABLE_BYTES:
            raise ValueError("candidate_export_too_large_use_smaller_page")
    content = data.getvalue()
    if len(content.encode()) > MAX_TABLE_BYTES:
        raise ValueError("candidate_export_too_large_use_smaller_page")
    return dict(
        format="csv", media_type="text/csv", content=content, sha256=hashlib.sha256(content.encode()).hexdigest(),
        scope=("Requested review IDs only. " if audit.get("review_only") else "Current prediction page only. ")
              + "Typed text prefixes protect spreadsheet identifiers. "
              "No observations, validation, selection or submission."
              + (_CLASS_SCOPE if class_split else "")
              + (" Nominal group coverage is not verified on these candidates. Bounds use target units."
                 if intervals else ""),
    )
