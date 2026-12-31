"""Reuse validated selection feedback on the same priced descriptor pool.

This is a planning handoff, not a reservation or a job-status oracle. The
current model still applies its full group, holdout and feasibility checks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Annotated

from chem_compute_core.runtime_support import JsonDict
from pydantic import Field

from chem_compute_ml.candidate_eligibility import ExactIdentifier
from chem_compute_ml.grouped_regression import _Record, timestamp

if TYPE_CHECKING:
    from chem_compute_ml.multiobjective_regression import MultiobjectiveFeedback
    from chem_compute_ml.regression_acquisition import AcquisitionFeedback

_Hash = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
_time: Callable[[str], datetime] = timestamp


class AcquisitionBalance(_Record):
    """Current cumulative charges and reservations, including outstanding attempts."""
    cost_unit: ExactIdentifier
    total: int = Field(ge=0)
    spent: int = Field(ge=0)
    reserved: int = Field(ge=0)


class NextRound(_Record):
    budget: AcquisitionBalance | None = Field(
        default=None, description="Override unallocated plan budget with current cumulative charges, counted once.",
    )
    retry_failed: list[ExactIdentifier] = Field(
        default_factory=list, description="Sample IDs reviewed for retry. Every target and attempt must have failed.",
    )
    count: int | None = Field(default=None, ge=1)
    predicted_at: str | None = None


class AcquisitionContinuation(_Record):
    """Copy from next_round.parameters; do not substitute another model or pool."""
    history_sha256: _Hash
    binding_sha256: _Hash

    def check(self, parameters: JsonDict, model: str, pool: str) -> None:
        from chem_compute_ml.matrix_regression import digest

        # One-shot caller choices can only narrow the bound eligible pool.
        limits = {key: value for key, value in parameters.items() if key != "manual_sample_ids"}
        if self.binding_sha256 != digest([self.history_sha256, model, pool, limits]):
            raise ValueError("acquisition_continuation_model_pool_or_parameters_mismatch")


def _history(
    feedback: AcquisitionFeedback | MultiobjectiveFeedback, pool: str,
    labelled: dict[str, set[str]] | None = None,
) -> tuple[str, set[str], set[str], JsonDict]:
    """Only explicit failures on every target and attempt can be released."""
    from chem_compute_ml.matrix_regression import digest

    selected: set[str] = set()
    protected: set[str] = set()
    settled: dict[tuple[str, str], str] = {}
    open_by_plan: JsonDict = {}
    history = []
    item: AcquisitionFeedback | MultiobjectiveFeedback | None = feedback
    while item is not None:
        if (
            not pool or item.plan.get("pool_sha256") != pool
            or item.plan.get("cost_unit") != feedback.plan["cost_unit"]
        ):
            raise ValueError("acquisition_continuation_requires_same_priced_pool")
        keys = {row["sample_id"] for row in item.plan["selected"]}
        selected.update(keys)
        reports = item.outcomes
        if isinstance(reports, dict):
            targets = {name: reports.get(name, []) for name in item.plan["targets"]}
        else:
            targets = {"single": reports}
        statuses = {}
        for name, outcomes in targets.items():
            target = name if isinstance(reports, dict) or not labelled else next(iter(labelled))
            statuses[name] = {row.sample_id: row.status for row in outcomes}
            # Walking backwards, consume a late result at the nearest earlier
            # attempt on this target, never at another retry or target.
            for key, state in statuses[name].items():
                if key not in keys:
                    settled[name, key] = state
            for key in sorted(keys) if labelled else keys:
                status: str | None = statuses[name].get(key)
                if status in (None, "running", "pending"):
                    status = settled.pop((name, key), status)
                # Missing reports can also indicate a directly appended label.
                if status != "failed":
                    protected.add(key)
                if labelled and status not in ("completed", "failed"):
                    if status is None and key in labelled[target]:
                        continue
                    work = open_by_plan.setdefault(item.expected_plan_sha256, {}).setdefault(target, {})
                    work.setdefault(status or "unreported", []).append(key)
        history.append([item.expected_plan_sha256, item.new_batches, statuses])
        item = item.previous
    return digest(history), selected, selected - protected, open_by_plan


def check_history(
    binding: AcquisitionContinuation, previous: AcquisitionFeedback | MultiobjectiveFeedback | None, pool: str,
) -> None:
    if previous is None or _history(previous, pool)[0] != binding.history_sha256:
        raise ValueError("acquisition_continuation_previous_feedback_mismatch")


def next_round(
    feedback: AcquisitionFeedback | MultiobjectiveFeedback, model_sha256: str | None, cutoffs: Iterable[str | None],
    labelled: dict[str, set[str]],
) -> JsonDict:
    """Produce parameters to join to the original rows after a successful fit."""
    from chem_compute_ml.matrix_regression import digest

    options = feedback.next_round
    if options is None:
        raise ValueError("acquisition_continuation_missing_options")
    plan = feedback.plan
    params = dict(plan["parameters"])
    params.pop("continuation", None)
    params.pop("manual_sample_ids", None)
    ledger = options.budget
    report: JsonDict = dict(
        status="blocked", parameters=None, previous_plan_sha256=feedback.expected_plan_sha256,
        previous_planned_cost=plan["cost"], cost_unit=plan["cost_unit"],
    )

    if ledger:
        if ledger.cost_unit != plan["cost_unit"]:
            return dict(report, reason="cost_unit_mismatch")
        # The fresh ledger supersedes the prior plan, not an additional charge.
        remaining = max(0, ledger.total - ledger.spent - ledger.reserved)
        report.update(budget_basis="caller_reported", budget=ledger.model_dump())
    else:
        # No evidence of refunds, even if some or all targets failed.
        remaining = params["budget"] - plan["cost"]
        report.update(budget_basis="unallocated_previous_plan")
    report.update(remaining_budget=remaining)
    pool = plan.get("pool_sha256")
    if not isinstance(pool, str) or len(pool) != 64:
        return dict(report, reason="missing_priced_pool")
    try:
        history, selected, failures, outstanding = _history(feedback, pool, labelled)
        report.update(open_by_plan=outstanding, retryable_failed=sorted(failures))
        if not remaining:
            return dict(report, status="budget_exhausted")
        if not model_sha256:
            return dict(report, reason="export_model_required")
        prior_time = params.get("predicted_at")
        if prior_time and (not options.predicted_at or _time(options.predicted_at) <= _time(prior_time)):
            return dict(report, reason="fresh_prediction_time_required")
        if options.predicted_at:
            prediction_time = _time(options.predicted_at)
            if any(not cutoff or prediction_time < _time(cutoff) for cutoff in cutoffs):
                return dict(report, reason="prediction_time_before_training_or_unverified")
    except ValueError as exc:
        return dict(report, reason=str(exc))
    retries = set(options.retry_failed)
    if not retries <= failures:
        return dict(report, reason="retry_requires_all_failed")
    if options.count is not None:
        if isinstance(feedback.outcomes, dict) and options.count > (16 if params.get("bayesian") else 128):
            return dict(report, reason="multiobjective_count_limit")
        params["count"] = options.count
    excluded = (selected | set(params.pop("exclude_candidates", []))) - retries
    if excluded:
        params["exclude_candidates"] = sorted(excluded)
    params.update(budget=remaining, predicted_at=options.predicted_at)
    params["continuation"] = dict(
        history_sha256=history, binding_sha256=digest([history, model_sha256, pool, params]),
    )
    return dict(
        report, status="ready", parameters=params,
        released=sorted(retries), pool_sha256=pool, model_sha256=model_sha256,
    )
