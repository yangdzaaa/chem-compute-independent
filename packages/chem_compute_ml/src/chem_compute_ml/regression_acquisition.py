"""Select candidates and bind their labels for the next grouped training round."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import Field, model_validator

from chem_compute_ml.grouped_regression import (
    GroupedRegression,
    _dataset_version,
    _Record,
    timestamp,
)
from chem_compute_ml.split_calibration import components


class AcquisitionRow(_Record):
    sample_id: str
    material_id: str
    parent_id: str
    rotation_group: str
    cost: int = Field(ge=1)
    species: str | None = None
    element: str | None = None
    material_class: str | None = None

    @property
    def split(self):
        return "candidate"


class Acquisition(_Record):
    rows: list[AcquisitionRow] = Field(min_length=1)
    count: int = Field(ge=1)
    budget: int = Field(ge=1)
    cost_unit: str
    diversity_weight: float = Field(ge=0, le=1)
    outside: Literal["explore", "exclude"]
    predicted_at: str | None = None
    selection_mode: Literal["greedy", "pareto"] = Field(
        default="greedy", exclude_if=lambda value: value == "greedy"
    )
    objectives: dict[
        Literal["prediction", "tree_std", "cost"], Literal["minimize", "maximize"]
    ] = Field(default_factory=dict, exclude_if=lambda value: not value)
    front_verification: Literal["botorch", "optuna"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_selection(self):
        if self.selection_mode == "pareto":
            if len(self.objectives) < 2:
                raise ValueError("acquisition_pareto_requires_two_objectives")
            if len(self.rows) > 10000:
                raise ValueError("acquisition_pareto_maximum_10000_rows")
            if self.front_verification and len(self.rows) > 512:
                raise ValueError("acquisition_external_front_maximum_512_rows")
            if any(row.cost > 2**53 for row in self.rows):
                raise ValueError("acquisition_pareto_cost_exceeds_exact_float_range")
        elif self.objectives or self.front_verification:
            raise ValueError("acquisition_objectives_require_pareto")
        return self


def _pareto_ranks(keys, objectives):
    """Layer exact dominance in lexicographic order, with linear temporary memory."""
    import numpy as np

    if not keys:
        return {}
    scores = np.asarray(objectives)
    order = np.lexsort(scores.T[::-1])
    sorted_scores = scores[order]
    ranks = np.zeros(len(keys), dtype=int)
    for i, point in enumerate(sorted_scores):
        preceding = sorted_scores[:i]
        dominates = (preceding <= point).all(axis=1) & (preceding < point).any(axis=1)
        ranks[i] = ranks[:i][dominates].max(initial=-1) + 1
    return {keys[j]: int(rank) for j, rank in zip(order, ranks, strict=True)}


def _verify_front(backend, values, expected):
    from importlib.metadata import version

    try:
        if backend == "botorch":
            import torch
            from botorch.utils.multi_objective.pareto import is_non_dominated

            mask = is_non_dominated(-torch.tensor(values, dtype=torch.float64), deduplicate=False)
            front = set(mask.nonzero().flatten().tolist())
        else:
            from optuna import create_study
            from optuna.trial import create_trial

            study = create_study(directions=["minimize"] * len(values[0]))
            study.add_trials(create_trial(values=point) for point in values)
            front = {trial.number for trial in study.best_trials}
    except (ImportError, OSError) as exc:
        raise ValueError(f"acquisition_front_verifier_unavailable:{backend}") from exc
    if front != expected:
        raise ValueError(f"acquisition_front_verification_mismatch:{backend}")
    return dict(backend=backend, version=version(backend), matching=True, front_count=len(front))


def propose(request, predictions, input_links, domain, scale, vectors, context):
    import numpy as np

    from chem_compute_ml.matrix_regression import digest

    plan = request.acquisition
    artifact = request.artifact
    if not input_links or not artifact.get("identity_bound"):
        raise ValueError("acquisition_requires_bound_electronic_matrix")
    training_data = artifact["dataset_version"]
    if plan.predicted_at is not None:
        predicted = timestamp(plan.predicted_at)
        cutoff = training_data["training_and_calibration_latest"]
        if cutoff is None or predicted < timestamp(cutoff):
            raise ValueError("acquisition_prediction_predates_training_or_calibration")
    by_id = {p["sample_id"]: p for p in predictions}
    links = {p["sample_id"]: p for p in input_links}
    domains = {row["sample_id"]: row for row in domain}
    if len(plan.rows) != len(by_id) or {row.sample_id for row in plan.rows} != by_id.keys():
        raise ValueError("acquisition_candidate_set_mismatch")
    groups = components(plan.rows)
    seen = {field: set(values) for field, values in artifact["seen"].items()}
    held_out = set(artifact.get("held_out_categories", []))
    category = artifact.get("leave_out_by")
    lookup = {
        key: np.asarray(vector, dtype=float) / scale
        for key, vector in zip(by_id, vectors, strict=True)
    }
    eligible, unavailable = {}, Counter()
    protected_groups = set()
    for group, row in zip(groups, plan.rows, strict=True):
        key = row.sample_id
        identity = row.model_dump()
        identity.update(links[key])
        metadata = context.get(key, {})
        if any(
            metadata[field] != identity[field]
            for field in ("parent_id", "material_id", "rotation_group", "element", "species")
            if metadata.get(field) is not None and identity.get(field) is not None
        ):
            raise ValueError("acquisition_candidate_metadata_mismatch:" + key)
        if not identity["task_id"] or any(
            str(identity[field]).strip().lower() in {"", "?", "unknown", "none", "n/a"}
            for field in ("material_id", "parent_id", "rotation_group")
        ):
            unavailable["missing_identity"] += 1
        elif any(
            (identity[field].lower() if field == "source_sha256" else identity[field]) in prior
            for field, prior in seen.items()
        ):
            unavailable["seen_identity"] += 1
            protected_groups.add(group)
        elif held_out and (not identity.get(category) or identity[category] in held_out):
            unavailable["holdout_category_or_missing"] += 1
            if identity.get(category) in held_out:
                protected_groups.add(group)
        elif plan.outside == "exclude" and domains[key]["status"] != "inside":
            unavailable["outside_or_unverified"] += 1
        else:
            eligible[key] = (group, identity)
    for key, (group, _) in list(eligible.items()):
        if group in protected_groups:
            del eligible[key]
            unavailable["linked_to_seen_or_holdout_family"] += 1
    pareto = plan.selection_mode == "pareto"
    verification = None
    if pareto:
        # A candidate that cannot fit the initial budget cannot define a feasible front.
        eligible = {
            key: entry for key, entry in eligible.items()
            if entry[1]["cost"] <= plan.budget
        }
        if "tree_std" in plan.objectives and any(
            by_id[key].get("tree_std") is None for key in eligible
        ):
            raise ValueError("acquisition_pareto_requires_ensemble_uncertainty")

        scores = [{**by_id[key], "cost": row["cost"]} for key, (_, row) in eligible.items()]
        objective_values = [
            [row[name] if direction == "minimize" else -row[name]
             for name, direction in plan.objectives.items()]
            for row in scores
        ]
        ranks = _pareto_ranks(list(eligible), objective_values)
        if plan.front_verification and objective_values:
            verification = _verify_front(
                plan.front_verification, objective_values,
                {i for i, key in enumerate(eligible) if ranks[key] == 0},
            )
    else:
        ranks = {key: 0 for key in eligible}

    # Rank by tree disagreement, then favor descriptor distance from the chosen batch.
    spreads = {key: by_id[key]["tree_std"] for key in eligible}
    maximum = max(spreads.values(), default=0) or 1
    selected = []
    remaining = plan.budget
    selected_groups = set()
    novelty = {key: 0.0 for key in eligible}

    def score(key):
        distance = novelty[key]
        return (1 - plan.diversity_weight) * spreads[key] / maximum + (
            plan.diversity_weight * distance / (1 + distance)
        )

    while len(selected) < plan.count:
        pool = [
            key
            for key, (group, row) in eligible.items()
            if group not in selected_groups and row["cost"] <= remaining
        ]
        if not pool:
            break
        key = min(pool, key=lambda item: (ranks[item], -score(item), eligible[item][1]["cost"], item))
        group, identity = eligible[key]
        selected.append(dict(
            identity, acquisition_score=score(key), domain=domains[key]["status"],
            **({"pareto_rank": ranks[key]} if pareto else {}),
        ))
        selected_groups.add(group)
        remaining -= identity["cost"]
        for other in pool:
            distance = float(np.linalg.norm(lookup[key] - lookup[other]))
            novelty[other] = distance if len(selected) == 1 else min(novelty[other], distance)
    result = dict(
        method="pareto_tree_disagreement_and_diversity_v1"
        if pareto else "tree_disagreement_and_greedy_feature_diversity_v1",
        parameters=plan.model_dump(exclude={"rows"}),
        artifact_sha256=request.expected_sha256,
        parent_request_sha256=artifact["request_sha256"],
        dataset_sha256=training_data["sha256"],
        pool_sha256=digest([row.model_dump() | links[row.sample_id] for row in plan.rows]),
        selected=selected,
        available=len(eligible),
        excluded=dict(unavailable),
        cost=plan.budget - remaining,
        cost_unit=plan.cost_unit,
        uncertainty_basis="Tree prediction spread is a heuristic.",
        selection_scope=(
            "Deterministic Pareto-front budget selection. Inclusion probabilities are unavailable."
            if pareto
            else "Deterministic budget selection. Inclusion probabilities are unavailable."
        ),
    )
    if pareto:
        result.update(selection_mode=plan.selection_mode, objectives=plan.objectives,
                      pareto_front_ids=sorted(key for key, rank in ranks.items() if rank == 0))
        if plan.front_verification:
            result["front_verification"] = verification
    return result | {"plan_sha256": digest(result)}


class FeedbackOutcome(_Record):
    sample_id: str
    status: Literal["completed", "failed", "running", "pending"]
    reason: str | None = None


class AcquisitionFeedback(_Record):
    plan: dict
    expected_plan_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    expected_artifact_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    outcomes: list[FeedbackOutcome] = Field(default_factory=list)
    new_batches: int = Field(default=1, ge=1)
    previous: AcquisitionFeedback | None = None


def bind_feedback(previous, incoming, provenance, raw):
    from chem_compute_ml.matrix_regression import digest

    feedback = AcquisitionFeedback.model_validate(raw)
    plan = {k: v for k, v in feedback.plan.items() if k != "plan_sha256"}
    if (
        plan.get("method") not in (
            "tree_disagreement_and_greedy_feature_diversity_v1",
            "pareto_tree_disagreement_and_diversity_v1",
        )
        or digest(plan) != feedback.expected_plan_sha256
        or feedback.plan.get("plan_sha256") != feedback.expected_plan_sha256
    ):
        raise ValueError("acquisition_plan_digest_mismatch")
    model = GroupedRegression.model_validate(previous)
    if digest(model.model_dump()) != plan["parent_request_sha256"]:
        raise ValueError("acquisition_parent_request_mismatch")
    if _dataset_version(model)["sha256"] != plan["dataset_sha256"]:
        raise ValueError("acquisition_parent_dataset_mismatch")
    if (
        feedback.expected_artifact_sha256 is not None
        and feedback.expected_artifact_sha256 != plan["artifact_sha256"]
    ):
        raise ValueError("acquisition_artifact_version_mismatch")
    selected = {r["sample_id"]: r for r in plan["selected"]}
    ids = [r["sample_id"] for r in incoming]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= selected.keys():
        raise ValueError("acquisition_feedback_sample_mismatch")
    outcomes = {row.sample_id: row for row in feedback.outcomes}
    if len(outcomes) != len(feedback.outcomes) or not outcomes.keys() <= selected.keys():
        raise ValueError("acquisition_feedback_outcome_identity_mismatch")
    for key, outcome in outcomes.items():
        if (outcome.status == "completed") != (key in ids):
            raise ValueError("acquisition_feedback_label_status_mismatch:" + key)
    predicted_at = plan["parameters"].get("predicted_at")
    for row, source in zip(incoming, provenance, strict=True):
        key = row["sample_id"]
        choice = selected[key]
        if (
            any(
                row[field] != choice[field]
                for field in ("task_id", "material_id", "parent_id", "rotation_group")
            )
            or any(
                choice.get(field) is not None and row[field] != choice[field]
                for field in ("element", "species", "material_class")
            )
            or (
                row["source_sha256"].lower() != choice["source_sha256"].lower()
                or source["id"] != key
                or digest(row["values"]) != choice["values_sha256"]
                or row["split"] != ("train" if model.coverage else None)
            )
        ):
            raise ValueError("acquisition_feedback_source_or_split_mismatch:" + key)
        if predicted_at is not None and (
            row.get("reference_available_at") is None
            or timestamp(row["reference_available_at"]) <= timestamp(predicted_at)
        ):
            raise ValueError("acquisition_feedback_reference_predates_prediction:" + key)
    failed = {key: row.reason for key, row in outcomes.items() if row.status == "failed"}
    return dict(
        plan_sha256=feedback.expected_plan_sha256,
        previous_artifact_sha256=plan["artifact_sha256"],
        appended=ids,
        previous_dataset_sha256=plan["dataset_sha256"],
        pending=sorted(selected.keys() - set(ids) - failed.keys()),
        failed=failed,
        running=sorted(key for key, row in outcomes.items() if row.status == "running"),
        holdout_reused=bool(model.coverage),
    )
