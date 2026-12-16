"""Select candidates and bind their labels for the next grouped training round."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import Field

from chem_compute_ml.grouped_regression import GroupedRegression, _Record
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


def propose(request, predictions, input_links, domain, scale, vectors, context):
    import numpy as np

    from chem_compute_ml.matrix_regression import digest

    plan = request.acquisition
    artifact = request.artifact
    if not input_links or not artifact.get("identity_bound"):
        raise ValueError("acquisition_requires_bound_electronic_matrix")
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
        elif held_out and (not identity.get(category) or identity[category] in held_out):
            unavailable["holdout_category_or_missing"] += 1
        elif plan.outside == "exclude" and domains[key]["status"] != "inside":
            unavailable["outside_or_unverified"] += 1
        else:
            eligible[key] = (group, identity)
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
        key = min(pool, key=lambda item: (-score(item), eligible[item][1]["cost"], item))
        group, identity = eligible[key]
        selected.append(dict(identity, acquisition_score=score(key), domain=domains[key]["status"]))
        selected_groups.add(group)
        remaining -= identity["cost"]
        for other in pool:
            distance = float(np.linalg.norm(lookup[key] - lookup[other]))
            novelty[other] = distance if len(selected) == 1 else min(novelty[other], distance)
    result = dict(
        method="tree_disagreement_and_greedy_feature_diversity_v1",
        parameters=plan.model_dump(exclude={"rows"}),
        artifact_sha256=request.expected_sha256,
        parent_request_sha256=artifact["request_sha256"],
        pool_sha256=digest([row.model_dump() | links[row.sample_id] for row in plan.rows]),
        selected=selected,
        available=len(eligible),
        excluded=dict(unavailable),
        cost=plan.budget - remaining,
        cost_unit=plan.cost_unit,
        uncertainty_basis="Tree prediction spread is a heuristic.",
    )
    return result | {"plan_sha256": digest(result)}


class AcquisitionFeedback(_Record):
    plan: dict
    expected_plan_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    new_batches: int = Field(default=1, ge=1)
    previous: AcquisitionFeedback | None = None


def bind_feedback(previous, incoming, provenance, raw):
    from chem_compute_ml.matrix_regression import digest

    feedback = AcquisitionFeedback.model_validate(raw)
    plan = {k: v for k, v in feedback.plan.items() if k != "plan_sha256"}
    if (
        plan.get("method") != "tree_disagreement_and_greedy_feature_diversity_v1"
        or digest(plan) != feedback.expected_plan_sha256
        or feedback.plan.get("plan_sha256") != feedback.expected_plan_sha256
    ):
        raise ValueError("acquisition_plan_digest_mismatch")
    model = GroupedRegression.model_validate(previous)
    if digest(model.model_dump()) != plan["parent_request_sha256"]:
        raise ValueError("acquisition_parent_request_mismatch")
    selected = {r["sample_id"]: r for r in plan["selected"]}
    ids = [r["sample_id"] for r in incoming]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= selected.keys():
        raise ValueError("acquisition_feedback_sample_mismatch")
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
    return dict(
        plan_sha256=feedback.expected_plan_sha256,
        previous_artifact_sha256=plan["artifact_sha256"],
        appended=ids,
        pending=sorted(selected.keys() - set(ids)),
        holdout_reused=bool(model.coverage),
    )
