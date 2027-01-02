"""Plan one bounded round from a verified ranking. Never submit or spend resources."""
from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from chem_compute_core.durable_state import durable_state_payload_sha256
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt, model_validator

from chem_compute_ml.candidate_eligibility import (
    candidate_parent,
    candidate_reference,
    finite_number,
    protect_siblings,
    selection_exclusion,
    validate_uncertainty,
    verified_identifier,
)
from chem_compute_ml.target_units import validate_prediction_pool

Ref = Annotated[str, Field(min_length=1, max_length=512, pattern=r"^\S(?:[^\n\r]*\S)?$")]
Units = Annotated[StrictInt, Field(ge=0)]
Identifier = Annotated[Ref, AfterValidator(verified_identifier)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class _CandidateCost(_Model):
    parent_ref: Identifier
    cost: StrictInt = Field(gt=0)


class _Baseline(_Model):
    """Same target, unit and split. The evaluation must declare the metric direction."""
    metric: Identifier
    direction: Literal["minimize", "maximize"]
    value: float
    evidence_ref: Identifier


class _Stability(_Model):
    """Ordered leading candidates on prior rounds and a separate verification."""
    previous_top: tuple[tuple[Identifier, ...], ...] = Field(min_length=2)
    independent_top: tuple[Identifier, ...] = Field(min_length=1)
    evidence_ref: Identifier

    @model_validator(mode="after")
    def validate_windows(self) -> _Stability:
        size = len(self.independent_top)
        for row in (*self.previous_top, self.independent_top):
            if len(row) != size or len(set(row)) != size:
                raise ValueError("ranking windows must contain equally many distinct candidates")
        return self


class _Objective(_Model):
    """Compare like-unit predictions, using acquisition order to break ties."""
    target_column: Ref
    unit: Ref = Field(description="Same scale as the target and predictions, no implicit conversion.")
    mode: Literal["minimize", "maximize", "target", "interval"]
    value: float | None = None
    lower: float | None = None
    upper: float | None = None
    lower_limit: float | None = None
    upper_limit: float | None = None
    max_uncertainty: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> _Objective:
        if (self.value is not None) != (self.mode == "target"):
            raise ValueError("only target mode requires a value")
        if self.mode == "interval":
            if self.lower is None or self.upper is None or self.upper < self.lower:
                raise ValueError("interval requires ordered lower and upper bounds")
        elif self.lower is not None or self.upper is not None:
            raise ValueError("lower and upper are interval-only")
        if self.lower_limit is not None and self.upper_limit is not None and self.lower_limit > self.upper_limit:
            raise ValueError("inverted prediction limits")
        return self

    def priority(self, row: dict[str, Any], uncertainty_field: str) -> float | None:
        x = row.get("prediction")
        if not finite_number(x):
            raise ValueError("objective ranking requires finite predictions")
        if self.max_uncertainty is not None:
            if uncertainty_field not in row:
                raise ValueError("uncertainty constraint requires uncertainty")
            if row[uncertainty_field] > self.max_uncertainty:
                return None
        if (self.lower_limit is not None and x < self.lower_limit) or (
            self.upper_limit is not None and x > self.upper_limit
        ):
            return None
        if self.value is not None:
            distance = abs(x - self.value)
        elif self.lower is not None and self.upper is not None:
            distance = max(0.0, self.lower - x, x - self.upper)
        else:
            return x if self.mode == "minimize" else -x
        if not math.isfinite(distance):
            raise ValueError("nonfinite target distance")
        return distance


class RoundBudget(_Model):
    """All charges use the same explicit integer unit. This is a plan, not a reservation."""
    unit: Identifier
    total: Units
    spent: Units
    reserved: Units
    max_new_parents: Units
    candidates: dict[Identifier, _CandidateCost] = Field(min_length=1)
    known_parent_refs: tuple[Identifier, ...] = ()
    held_out_parent_refs: tuple[Identifier, ...] = ()
    exclude_candidates: tuple[Identifier, ...] = ()
    baseline: _Baseline | None = None
    stability: _Stability | None = None
    objective: _Objective | None = None


def prospective_exclusions(
    budget: RoundBudget, records: list[dict[str, Any]], scores: list[dict[str, Any]], held: set[str],
) -> tuple[str, ...]:
    """Apply a reopened full-pool identity review before any eligibility filter or top-k."""
    pool = {r["sample_id"]: r for r in records}
    if (not isinstance(scores, list) or not all(isinstance(s, dict) for s in scores)
            or len(scores) != len(pool) or {candidate_reference(s) for s in scores} != pool.keys()
            or pool.keys() != budget.candidates.keys()):
        raise ValueError("prospective_guard_requires_exact_pool_scores_and_costs")
    reserved = set(budget.held_out_parent_refs)
    blocked = set()
    for score in scores:
        key = candidate_reference(score)
        row = pool[key]
        parent = row["parent_id"]
        if parent != budget.candidates[key].parent_ref or parent != candidate_parent(score):
            raise ValueError(f"prospective_guard_parent_mismatch:{key}:check_cost_and_score_parent_ref")
        for source in (score, score.get("identity_refs")):
            if isinstance(source, dict) and any(
                k in source and source[k] != row.get(k) for k in (
                    "sample_id", "material_id", "rotation_group", "element", "task_id",
                    "source_sha256", "structure_sha256",
                )
            ):
                raise ValueError("prospective_guard_candidate_identity_mismatch")
        if (row["linked_partitions"] or row["purpose"] != "review_new_parent_same_element"
                or parent in reserved or key in held or selection_exclusion(score) == "held_out"):
            blocked.add(row["candidate_family"])
    excluded = {key for key, row in pool.items() if row["candidate_family"] in blocked}
    return tuple(sorted(excluded.union(budget.exclude_candidates)))


class RoundDecision(_Model):
    budget_sha256: str
    unit: Ref
    remaining_before_plan: Units
    planned_cost: Units
    remaining_after_plan: Units
    new_parent_refs: tuple[Ref, ...]
    skipped: dict[str, int]
    stop_reason: str | None
    validation_scope: Literal["single_group_descriptive_only"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    evidence_origin: Literal["caller_reported"] = "caller_reported"


def select_round(
    budget: RoundBudget, ranked: list[dict[str, Any]], top_k: int, metrics: dict[str, float],
    *, target_column: str, metric_directions: dict[str, str], uncertainty_field: str,
    eligibility_exclusions: dict[str, str] | None = None,
    held_parents: dict[str, str] | None = None,
    model_unit: str | None = None,
) -> tuple[list[dict[str, Any]], RoundDecision]:
    """Select in acquisition order and report additional family vetoes to the bridge."""
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if verified_identifier(uncertainty_field) == "prediction":
        raise ValueError("uncertainty_field must be separate from prediction")
    refs = {candidate_reference(item) for item in ranked}
    if len(refs) != len(ranked):
        raise ValueError("duplicate candidate_ref in round ranking")
    costs = budget.candidates
    withheld = dict(eligibility_exclusions or {})
    # Imported benchmarks can omit disqualified rows. Either a full cost
    # manifest or one restricted to the remaining pool is sufficient.
    pool = refs | withheld.keys()
    # Older imports omitted the exact CSV matches before attaching prices.
    # Continue accepting that complete manifest, but never an arbitrary subset.
    legacy = pool - {k for k, reason in withheld.items() if reason == "known_frozen_label_key"}
    if costs.keys() not in (refs, pool, legacy) or not set(budget.exclude_candidates) <= pool:
        raise ValueError("costs must cover the exact candidate pool and exclusions must belong to it")
    if budget.objective:
        if budget.objective.target_column != target_column:
            raise ValueError("round objective must match the model output target")
        validate_prediction_pool(
            ranked, target_column=target_column, model_unit=model_unit,
            metrics=metrics, objective_unit=budget.objective.unit,
        )
    available = max(0, budget.total - budget.spent - budget.reserved)
    known = set(budget.known_parent_refs)
    held_out = set(budget.held_out_parent_refs)
    excluded = set(budget.exclude_candidates)
    skipped: dict[str, int] = {}
    eligible = []
    for row in ranked:
        ref = row["candidate_ref"]
        declared = candidate_parent(row)
        if cause := selection_exclusion(row):
            withheld[ref] = cause
        elif declared == "":
            withheld[ref] = "unverified"
        elif declared and declared != costs[ref].parent_ref:
            raise ValueError("round budget parent_ref disagrees with candidate identity")
    if "held_out" in withheld.values():
        families = {ref: item.parent_ref for ref, item in costs.items()}
        for ref, parent in (held_parents or {}).items():
            if families.setdefault(ref, parent) != parent:
                raise ValueError("round budget parent_ref disagrees with held-out candidate")
        protect_siblings(families, withheld)
        if eligibility_exclusions is not None:
            eligibility_exclusions.update(withheld)
    for row in ranked:
        ref = row["candidate_ref"]
        if ref in withheld:
            continue
        parent = costs[ref].parent_ref
        if parent in held_out:
            skipped["held_out"] = skipped.get("held_out", 0) + 1
        elif ref in excluded:
            skipped["excluded"] = skipped.get("excluded", 0) + 1
        elif uncertainty_field not in row:
            # A proposal needs an uncertainty even without an upper bound.
            # Never consume the slot or charge a row the bridge cannot emit.
            skipped["missing_uncertainty"] = skipped.get("missing_uncertainty", 0) + 1
        else:
            validate_uncertainty(row[uncertainty_field])
            eligible.append(row)

    for cause in withheld.values():
        skipped[cause] = skipped.get(cause, 0) + 1
    if budget.objective:
        priorities = []
        for row in eligible:
            priority = budget.objective.priority(row, uncertainty_field)
            if priority is None:
                skipped["constraint"] = skipped.get("constraint", 0) + 1
            else:
                priorities.append((priority, row))
        eligible = [row for _, row in sorted(priorities, key=lambda pair: pair[0])]

    reason = None
    if budget.baseline:
        baseline = budget.baseline
        expected = "lower_is_better" if baseline.direction == "minimize" else "higher_is_better"
        if baseline.metric not in metric_directions:
            raise ValueError("baseline requires an explicit evaluation metric direction")
        if metric_directions[baseline.metric] != expected:
            raise ValueError("baseline direction contradicts the evaluation")
        score = metrics.get(baseline.metric)
        if not finite_number(score):
            raise ValueError("baseline metric must be present in the evaluation")
        if not (score < baseline.value if baseline.direction == "minimize" else score > baseline.value):
            reason = "baseline_not_improved"
    if budget.stability:
        history = budget.stability
        leading = tuple(row["candidate_ref"] for row in eligible[:len(history.independent_top)])
        if leading == history.independent_top and all(row == leading for row in history.previous_top):
            reason = reason or "ranking_confirmed"
    if not available:
        reason = "budget_exhausted"

    selected: list[dict[str, Any]] = []
    new: set[str] = set()
    remaining = available
    if reason is None:
        for row in eligible:
            entry = costs[row["candidate_ref"]]
            parent = entry.parent_ref
            is_new = parent not in known and parent not in new
            if is_new and len(new) >= budget.max_new_parents:
                skipped["new_parent_limit"] = skipped.get("new_parent_limit", 0) + 1
                continue
            if entry.cost > remaining:
                skipped["insufficient_budget"] = skipped.get("insufficient_budget", 0) + 1
                continue
            selected.append(row)
            if is_new:
                new.add(parent)
            remaining -= entry.cost
            if len(selected) >= top_k:
                break
        if not selected:
            reason = ("no_eligible_candidates" if not eligible else
                      "insufficient_budget" if "insufficient_budget" in skipped else "new_parent_limit")
    return selected, RoundDecision(
        budget_sha256=durable_state_payload_sha256(budget.model_dump(mode="json")),
        unit=budget.unit, remaining_before_plan=available, planned_cost=available - remaining,
        remaining_after_plan=remaining, new_parent_refs=tuple(sorted(new)), skipped=skipped,
        stop_reason=reason,
    )
