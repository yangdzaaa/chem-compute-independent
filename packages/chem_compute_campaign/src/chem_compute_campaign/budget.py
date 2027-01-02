"""Plan fixed-frame work from explicit inputs. No scheduler, file or ledger access."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from typing import Annotated, Literal, get_args

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic.json_schema import SkipJsonSchema


def _visible(value: str) -> str:
    if not any(c.isprintable() and not c.isspace() for c in value):
        raise ValueError("visible_label_required")
    return value


Stage = Literal["optimization", "single_point", "vibration"]
STAGES = get_args(Stage)
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Label = Annotated[str, Field(pattern=r"\S"), AfterValidator(_visible)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Request(_Strict):
    id: Label
    role: Literal["reference", "candidate"] = "candidate"
    structure_sha256: Digest
    engine: Label
    version: Label
    method: Label
    environment: Label
    input_sha256: Digest | SkipJsonSchema[None] = None
    boundary: Label | SkipJsonSchema[None] = None
    reference_state: Label | SkipJsonSchema[None] = None
    constraints: Label
    charge: int
    multiplicity: Annotated[int, Field(gt=0)]
    stages: list[Stage] = Field(min_length=1, max_length=len(STAGES))

    @field_validator("stages")
    @classmethod
    def distinct_stages(cls, stages: list[Stage]) -> list[Stage]:
        if len(stages) != len(set(stages)):
            raise ValueError("duplicate_stage")
        return stages

    @field_validator("input_sha256", "boundary", "reference_state")
    @classmethod
    def preserve_binding(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("explicit_budget_binding_required")
        return value


class _Roster(_Strict):
    defaults: dict = Field(default_factory=dict)
    items: list[object]


class _Quote(_Strict):
    currency: Annotated[str, Field(pattern="^[A-Z]{3}$")]
    source_ref: Label
    minor_per_stage: dict[Stage, Annotated[int, Field(ge=0)]]


class _Receipt(_Strict):
    key: Digest
    structure_sha256: Digest
    result_id: Label
    artifact_sha256: Digest
    observed_sha256: Digest
    source_ref: Label
    accepted: bool
    integrity_passed: bool
    acceptance_withdrawn: bool = False


class _Budget(_Roster):
    previous: _Roster | None = None
    rates: _Quote | None = None
    receipts: list[object] = Field(default_factory=list)
    detail_limit: int = Field(default=20, ge=0, le=200)
    offset: int = Field(default=0, ge=0)


def budget_schema():
    """Inline definitions for embedding below efficiency in the router's schema."""
    schema = _Budget.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(value):
        if isinstance(value, list):
            return [inline(v) for v in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            return inline(definitions[value["$ref"].split("/")[-1]])
        return {k: inline(v) for k, v in value.items()}

    schema = inline(schema)
    schema["description"] = (
        "Offline fixed-frame cost preview. Merge defaults with each item. "
        "Follow next_error_offset with the same roster. For invalid items use section and zero-based "
        "index; id is diagnostic only for unique simple labels within that roster. missing_fields lists "
        "absent inputs; other fields need correction. Prior plans are not completed results. "
        "For children awaiting optimized geometry, omit structure_sha256; never use the initial frame. "
        "unbound_geometry_demands counts otherwise valid unique-ID requests before deduplication, "
        "not ready jobs or savings. Match errors[].id to chem_compute_campaign_plan_dag dependency_blockers "
        "and ready_task_ids; bind only a reviewed output geometry. For incomplete plans "
        "bound_stage_comparison compares only valid, unique IDs with a shared stage. "
        "changed_required_unique counts distinct current jobs for changed demands without "
        "verified reuse; not net additions, prices or DAG readiness."
    )
    # Per-row validation belongs to the planner so one bad entry cannot drop a batch.
    fields = _Request.model_json_schema()["properties"]
    for name in ("input_sha256", "boundary", "reference_state"):
        fields[name].pop("default", None)
    for roster in (schema, schema["properties"]["previous"]["anyOf"][0]):
        roster["properties"]["items"]["description"] = (
            "id, structure_sha256, stages (optimization, single_point, vibration), optional role "
            "(candidate or reference). Each item or its defaults must declare engine, version, "
            "method, environment, constraints, charge and multiplicity. Optional input_sha256, "
            "boundary and reference_state distinguish otherwise identical jobs. Omit unknown "
            "optional fields. Explicit null cannot clear inherited identity."
        )
        roster["properties"]["defaults"]["properties"] = {k: fields[k] for k in _DEFAULT_FIELDS}
    schema["properties"]["receipts"]["description"] = (
        "One current review per key with result_id, structure_sha256, source_ref, "
        "artifact_sha256, observed_sha256, integrity_passed, accepted and optional acceptance_withdrawn. "
        "A combined output may support separate stage reviews. Distinct keys for the same stage "
        "require independently verified artifacts (e.g. separately extracted segments), not renamed "
        "results or source references. Review conflicts before planning any rerun. "
        "verified_reuse checks supplied fields only. No files, ledger or acceptance are reopened. "
        "For molecular children pass this budget to conformer_inputs review_only workload_review.budget. "
        "Replace receipts with workload.budget_handoff.receipts only for a child-only estimate. Match retained child_inventory "
        "to details by optimized candidate_id (structure_sha256), role (frequency = vibration) and "
        "input_sha256, not display IDs. Require matching conditions and a separate review of the same "
        "output; use its pinned digest and the fresh source.expected_sha256 as observed_sha256."
    )
    return schema


_DEFAULT_FIELDS = sorted(set(_Request.model_fields) - {"id", "structure_sha256", "role", "stages"})


def _roster(data, section, errors, bindings=None):
    if data.defaults.keys() - set(_DEFAULT_FIELDS):
        raise ValueError("invalid_budget_defaults")
    ids = Counter(item["id"] for item in data.items if isinstance(item, dict) and isinstance(item.get("id"), str))
    valid = {}
    first_valid_index = {}
    conflicts = set()
    invalid_ids = set()
    for index, item in enumerate(data.items):
        try:
            if not isinstance(item, dict):
                raise ValueError
            request = _Request.model_validate({**data.defaults, **item})
        except ValueError as exc:
            # Report schema field names, never the raw error input or caller-defined keys.
            issues = exc.errors(include_input=False) if isinstance(exc, ValidationError) else []
            fields = {e["loc"][0] if e["loc"][0] in _Request.model_fields else "extra_field"
                      for e in issues if e["loc"]}
            error = dict(section=section, index=index, reason="invalid_item", fields=sorted(fields),
                         missing_fields=sorted(e["loc"][0] for e in issues if e["type"] == "missing"))
            name = item.get("id") if isinstance(item, dict) else None
            if isinstance(name, str):
                invalid_ids.add(name)
                if ids[name] > 1:
                    error["duplicate_id"] = True
                elif "id" not in fields and re.fullmatch(r"\w[\w.-]{0,127}", name):
                    error["id"] = name
            errors.append(error)
            continue
        first_valid_index.setdefault(request.id, index)
        request.stages.sort()
        if valid.setdefault(request.id, request) != request:
            conflicts.add(request.id)
    for name in sorted(conflicts | (invalid_ids & valid.keys())):
        del valid[name]
        errors.append(dict(section=section, index=first_valid_index[name], duplicate_id=True,
                           reason="conflicting_request_id"))
    jobs = {}
    for item in valid.values():
        # Keep existing keys stable when no extra bindings were supplied.
        identity = item.model_dump(exclude={"role", "stages", "id"}, exclude_none=True)
        for stage in item.stages:
            payload = json.dumps(["budget.v1", stage, identity], sort_keys=True, separators=(",", ":"))
            key = hashlib.sha256(payload.encode()).hexdigest()
            if bindings is not None and ids[item.id] == 1:
                bindings[item.id, stage] = (first_valid_index[item.id], key, identity)
            job = jobs.setdefault(key, dict(stage=stage, structure_sha256=item.structure_sha256,
                                            demand_count=0, reference_count=0, ids=[]))
            if item.input_sha256 is not None:
                job["input_sha256"] = item.input_sha256
            job["demand_count"] += 1
            job["reference_count"] += int(item.role == "reference")
            if len(job["ids"]) < 10:
                job["ids"].append(item.id)
    return jobs


def _bound_stage_comparison(current, previous, replacements, offset, limit):
    """Only common ID/stage pairs can establish changes; unmatched rows are not deletions."""
    compared = changed = 0
    changes = []
    required = {}
    for pair, (index, key, identity) in current.items():
        if pair not in previous:
            continue
        compared += 1
        old_index, old_key, prior = previous[pair]
        if key == old_key:
            continue
        if key not in replacements:
            required[key] = pair[1]
        if offset <= changed < offset + limit:
            changes.append(dict(
                index=index, previous_index=old_index, stage=pair[1], key=key, previous_key=old_key,
                changed_fields=sorted(k for k in identity.keys() | prior.keys() if identity.get(k) != prior.get(k)),
                verified_reuse=key in replacements,
            ))
        changed += 1
    counts = Counter(required.values())
    return dict(
        scope="valid_unique_id_stage_pairs_only", compared_demands=compared, changed_demands=changed,
        changed_required_unique={stage: counts[stage] for stage in STAGES},
        changes=changes, next_offset=offset + limit if limit and offset + limit < changed else None,
    )


def _unbound_geometry_demands(items, errors):
    """Report requested stages only. Missing geometry alone says nothing about DAG readiness."""
    counts = Counter()
    if errors:
        for error in errors:
            # Called before previous plans and receipts are processed. All other
            # fields must have passed _Request, and an invalid digest isn't absent.
            if error.get("fields") != ["structure_sha256"]:
                continue
            item = items[error["index"]]
            if "structure_sha256" in item or error.get("duplicate_id"):
                continue
            stages = item["stages"]
            error["stages"] = list(stages)
            counts.update(stages)
    return {stage: counts[stage] for stage in STAGES}


def _replacements(receipts, jobs, errors):
    reviews = {}
    invalid = set()
    bindings = {}
    review_indices = {}
    invalid_results = set()
    for index, item in enumerate(receipts):
        try:
            receipt = _Receipt.model_validate(item)
        except ValidationError:
            errors.append(dict(section="receipts", index=index, reason="invalid_receipt"))
            if isinstance(item, dict) and isinstance(item.get("key"), str):
                invalid.add(item["key"])
            # A malformed withdrawal may still identify the result even if its key is lost.
            if isinstance(item, dict) and isinstance(item.get("result_id"), str):
                invalid_results.add(item["result_id"])
            continue
        key = receipt.key
        review_indices.setdefault(key, index)
        original = bindings.setdefault(receipt.result_id, key)
        if original != key or reviews.setdefault(key, receipt) != receipt:
            invalid.update((original, key))
            errors.append(dict(section="receipts", index=index, reason="conflicting_receipt"))
        elif key in jobs and (
            receipt.structure_sha256 != jobs[key]["structure_sha256"]
            or receipt.artifact_sha256 != receipt.observed_sha256
        ):
            invalid.add(key)
            errors.append(dict(section="receipts", index=index, reason="identity_mismatch"))
    invalid.update(bindings[result] for result in invalid_results if result in bindings)
    # A single Opt+Freq log can support both stages, but aliases cannot establish
    # two distinct calculations for the same stage (e.g. gas and solvated SP).
    eligible = {k: r for k, r in reviews.items()
                if k in jobs and k not in invalid and r.accepted and r.integrity_passed and not r.acceptance_withdrawn}
    claims = {}
    for key, receipt in eligible.items():
        stage = jobs[key]["stage"]
        original = claims.setdefault((stage, receipt.artifact_sha256), key)
        if original != key:
            invalid.update((original, key))
            errors.append(dict(section="receipts", index=review_indices[key], stage=stage,
                               conflicting_index=review_indices[original], reason="same_stage_artifact_conflict",
                               next_action="verify_separate_artifacts_or_extracted_segments_before_rerun"))
    return {k: (r.result_id, review_indices[k]) for k, r in eligible.items() if k not in invalid}


def preview_budget(spec):
    """Keep scheduling deltas, verified savings and price comparisons independent."""
    try:
        data = _Budget.model_validate(spec)
    except ValidationError as exc:
        raise ValueError("invalid_budget_specification") from exc
    errors = []
    current_bindings, prior_bindings = {}, {}
    jobs = _roster(data, "items", errors, current_bindings if data.previous else None)
    unbound = _unbound_geometry_demands(data.items, errors)
    complete = not errors
    previous = _roster(data.previous, "previous", errors, prior_bindings) if data.previous else {}
    comparable = not errors
    replacements = _replacements(data.receipts, jobs, errors)
    keys, old = jobs.keys(), previous.keys()

    def counts(group):
        result = Counter((jobs.get(k) or previous[k])["stage"] for k in group)
        return {stage: result[stage] for stage in STAGES}

    breakdown = dict(
        unique=counts(keys),
        previous=counts(old),
        retained=counts(keys & old),
        added=counts(keys - old),
        removed=counts(old - keys),
        verified_reuse=counts(replacements),
        required=counts(keys - replacements.keys()),
        added_required=counts(keys - old - replacements.keys()),
        shared_references=counts(k for k, j in jobs.items() if j["reference_count"] and j["demand_count"] > 1),
    )
    prices = None
    if data.rates:
        rates = data.rates.minor_per_stage
        prices = {
            field: sum(n * rates.get(stage, 0) for stage, n in values.items())
            if all(not n or stage in rates for stage, n in values.items()) else None
            for field, values in breakdown.items()
        }
        prices["net_change"] = (
            prices["unique"] - prices["previous"]
            if prices["unique"] is not None and prices["previous"] is not None else None
        )
        if not complete:
            prices = dict.fromkeys(prices)
    if not comparable:
        if data.previous:
            breakdown["bound_stage_comparison"] = _bound_stage_comparison(
                current_bindings, prior_bindings, replacements, data.offset, data.detail_limit,
            )
        for field in ("retained", "added", "removed", "added_required"):
            breakdown[field] = None
            if prices is not None:
                prices[field] = None
        if prices is not None:
            prices["previous"] = prices["net_change"] = None
    start, stop = data.offset, data.offset + data.detail_limit
    ordered = sorted(jobs, key=lambda k: (k in old, k)) if data.detail_limit else []
    removed = sorted(old - keys) if data.detail_limit and comparable else []
    details = []
    for key in ordered[start:stop]:
        job = jobs[key]
        cost = data.rates.minor_per_stage.get(job["stage"]) if data.rates else None
        result_id, receipt_index = replacements.get(key, (None, None))
        details.append(dict(
            key=key, **job, retained=key in old if comparable else None, result_id=result_id,
            receipt_index=receipt_index,
            unit_fee_minor=cost, required_fee_minor=0 if key in replacements else cost,
        ))
    return dict(
        version="budget.v1", status="partial" if errors else "ok", submitted=False,
        scope="valid_requests_only" if not complete else "supplied_requests",
        reuse_basis=dict(
            scope="conditional_on_supplied_receipts_only", artifacts_reopened=False,
            acceptance_independently_verified=False,
            note="verified_reuse and required are conditional estimates, not actual savings. "
                 "unique is before deductions and covers only valid requests. "
                 "Recheck source artifacts and acceptance before excluding work.",
        ),
        unbound_geometry_demands=unbound,
        demands=sum(j["demand_count"] for j in jobs.values()), **breakdown,
        rates=data.rates.model_dump() if data.rates else None, estimated_fee_minor=prices,
        details=details, next_offset=stop if data.detail_limit and stop < len(jobs) else None,
        removed_details=[dict(key=k, **previous[k]) for k in removed[start:stop]],
        next_removed_offset=stop if stop < len(removed) else None,
        error_count=len(errors), errors=errors[start:stop],
        next_error_offset=stop if data.detail_limit and stop < len(errors) else None,
    )


def molecular_budget_handoff(params, engine, inventory):
    """Filter supplied Freq/SP reviews against this invocation's child inventory, never I/O."""
    policy = params["workload_review"]
    try:
        data = _Budget.model_validate(policy["budget"])
    except ValidationError as exc:
        raise ValueError("invalid_budget_specification") from exc
    errors, bindings = [], {}
    jobs = _roster(data, "items", errors, bindings)
    approved = _replacements(data.receipts, jobs, errors)
    identities = {key: identity for _, key, identity in bindings.values()}
    rows = {}
    for position, child in enumerate(inventory):
        rows.setdefault((child["candidate_id"], child.get("role")), []).append(position)

    # A single deck matching multiple distinct cost keys cannot establish
    # which version or reference conditions were reviewed.
    def signature(job):
        return job["structure_sha256"], job["stage"], job.get("input_sha256")

    counts = Counter(map(signature, jobs.values()))
    checks, refreshed = [], []
    for key, job in jobs.items():
        candidate, stage, deck = signature(job)
        check = dict(key=key, stage=stage, structure_sha256=candidate)
        checks.append(check)
        if stage == "optimization":
            check.update(status="outside_child_review")
            continue
        identity = identities.get(key)
        role = "frequency" if stage == "vibration" else "single_point"
        positions = rows.get((candidate, role), [])
        if not deck or not positions:
            check.update(status="missing", reason="input_sha256_required" if not deck else "child_output_missing")
            continue
        # The same geometry and level can have separate gas and solvent decks.
        # Exclude only a proven different input, never an unreadable sibling.
        if len(positions) > 1:
            positions = [i for i in positions if not (
                inventory[i].get("reason") == "followup_input_revision_mismatch"
                and inventory[i].get("expected_input_sha256") == deck
                and inventory[i].get("observed_input_sha256")
                and inventory[i]["observed_input_sha256"] != deck
            )]
            if not positions:
                check.update(status="mismatch", reason="child_input_not_confirmed")
                continue
        if len(positions) != 1 or counts[signature(job)] != 1 or not identity:
            check.update(status="ambiguous", child_indices=positions)
            continue
        child = inventory[positions[0]]
        check["child_index"] = positions[0]
        if child.get("reason") == "ambiguous_followup_output":
            check.update(status="ambiguous")
            continue
        model = policy.get("electronic_model" if role == "frequency" else "single_point_model") or {}
        medium = model.get("environment", "")
        if model.get("solvation_model"):
            medium = f"{model['solvation_model']}({medium})"
        if (identity["engine"] != engine or identity["constraints"] != "none"
                or identity["charge"] != params["charge"] or identity["multiplicity"] != params["multiplicity"]
                or identity["method"] != f"{model.get('method')}/{model.get('basis')}"
                or identity["environment"].casefold() != medium.casefold()):
            check.update(status="mismatch", reason="child_settings_mismatch")
            continue
        if deck != child.get("expected_input_sha256") or deck != child.get("observed_input_sha256"):
            check.update(status="mismatch", reason="child_input_not_confirmed")
            continue
        if key not in approved:
            check.update(status="unreviewed", reason="eligible_prior_receipt_required")
            continue
        index = approved[key][1]
        check["receipt_index"] = index
        prior = data.receipts[index]
        pin = child.get("source") or {}
        digest = pin.get("expected_sha256")
        if not digest:
            check.update(status="missing", reason=child.get("reason", "output_not_confirmed"))
        elif (pin.get("path") != prior["source_ref"] or pin.get("candidate_id") != candidate
              or pin.get("expected_segment_sha256") != digest):
            check.update(status="mismatch", reason="single_reviewed_output_required")
        elif prior["artifact_sha256"] != digest:
            check.update(status="changed")
            refreshed.append(dict(prior, observed_sha256=digest, integrity_passed=False))
        elif child["status"] != "retained":
            check.update(status="unresolved", reason=child.get("reason"))
        else:
            check.update(status="matched")
            refreshed.append(dict(prior))
    return dict(
        checks=checks, errors=errors, receipts=refreshed, acceptance_independently_verified=False,
        scope="child_files_only_prior_acceptance_and_engine_version_supplied_not_verified",
        next_action="Replace efficiency.budget.receipts with receipts for this child-only estimate. "
                    "Resolve missing or ambiguous evidence before rerunning; no new approval or submission.",
    )
