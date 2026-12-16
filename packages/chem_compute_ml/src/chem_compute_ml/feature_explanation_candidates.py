"""Pairwise attributions and sensitivity of model-based candidate screening."""

from collections import defaultdict
from math import fsum, isfinite
from typing import Literal

from pydantic import Field

from chem_compute_ml.feature_explanation_statistics import paired_effect
from chem_compute_ml.grouped_regression import _Record
from chem_compute_ml.matrix_regression import digest


class CandidateContext(_Record):
    material_id: str
    parent_id: str
    composition: str
    species: str
    coverage_ml: float = Field(gt=0)
    reference: str
    settings_hash: str


class CandidatePair(_Record):
    left: str
    right: str


class DescriptorRatio(_Record):
    numerator: str
    denominator: str
    minimum_abs_denominator: float = Field(gt=0)


class CandidateRanking(_Record):
    removed_features: list[str] = Field(min_length=1, max_length=128)
    k: int = Field(ge=1, le=1000)
    degeneracy: float = Field(ge=0)
    direction: Literal["lower", "higher"] = "lower"


def pair_report(pair, records, contexts, artifact, ratios, columns):
    left, right = (records[key] for key in (pair.left, pair.right))
    evidence = dict(
        left=dict(
            domain=left["domain"],
            source=left["source"],
            feature_vector_sha256=left["feature_vector_sha256"],
        ),
        right=dict(
            domain=right["domain"],
            source=right["source"],
            feature_vector_sha256=right["feature_vector_sha256"],
        ),
    )
    reasons = comparison_reasons([left, right], contexts, artifact["label_context"])
    base = right["baseline"] - left["baseline"]
    contributions = {
        name: right["contributions"][name] - value for name, value in left["contributions"].items()
    }
    delta = right["prediction"] - left["prediction"]
    residual = fsum([base, *contributions.values(), -delta])
    tolerance = left["additivity_tolerance"] + right["additivity_tolerance"]
    if abs(residual) > tolerance:
        raise ValueError("candidate_pair_additivity_failed")
    return dict(
        left=pair.left,
        right=pair.right,
        direction="right_minus_left",
        status="prediction_contrast" if not reasons else "model_only_incomparable",
        comparability_reasons=reasons,
        unit=artifact["target"]["unit"],
        prediction_delta=delta,
        baseline_delta=base,
        contributions=contributions,
        additivity_residual=residual,
        additivity_tolerance=tolerance,
        training_reference=artifact["label_context"],
        training_median=artifact["training_median"],
        coverage={
            key: contexts[key].coverage_ml for key in (pair.left, pair.right) if key in contexts
        },
        evidence=evidence,
        descriptor_ratios=[
            dict(
                numerator=ratio.numerator,
                denominator=ratio.denominator,
                unit=f"({columns[ratio.numerator]})/({columns[ratio.denominator]})",
                left=values[pair.left],
                right=values[pair.right],
            )
            for ratio, values in ratios
        ],
        scientific_qualification="not_assessed",
    )


def comparison_reasons(records, contexts, training_reference):
    reasons = []
    declared = [contexts.get(row["sample_id"]) for row in records]
    if None in declared:
        reasons.append("candidate_context_incomplete")
    else:
        for field in ("composition", "species", "coverage_ml", "settings_hash", "reference"):
            if len({getattr(row, field) for row in declared}) != 1:
                reasons.append(f"heterogeneous_{field}")
        if not training_reference or any(
            row.reference != training_reference["reference"]
            or row.settings_hash != training_reference["settings_hash"]
            for row in declared
        ):
            reasons.append("training_reference_mismatch")
    if any(row["domain"]["status"] != "inside" for row in records):
        reasons.append("descriptor_support_incomplete")
    return reasons


def ratio_evidence(request, vectors, column_names):
    index = {name: i for i, name in enumerate(column_names)}
    result = []
    for ratio in request:
        if {ratio.numerator, ratio.denominator} - index.keys():
            raise ValueError("unknown_ratio_descriptor")
        num, den = index[ratio.numerator], index[ratio.denominator]
        values = {}
        for sample, vector in vectors.items():
            if abs(vector[den]) < ratio.minimum_abs_denominator:
                values[sample] = dict(value=None, reason="denominator_below_limit")
            else:
                value = float(vector[num]) / float(vector[den])
                values[sample] = (
                    dict(value=value, reason=None)
                    if isfinite(value)
                    else dict(value=None, reason="ratio_not_finite")
                )
        result.append((ratio, values))
    return result


def ranking_report(plan, records, alternate, contexts, artifact, bootstrap):
    from scipy.stats import spearmanr

    cohorts = defaultdict(list)
    for row in records.values():
        context = contexts.get(row["sample_id"])
        if context:
            key = (
                context.composition,
                context.species,
                context.coverage_ml,
                context.reference,
                context.settings_hash,
            )
            cohorts[key].append(row)
    reports = []
    all_materials, membership_changes, top_k_changes = [], [], []
    sign = 1 if plan.direction == "lower" else -1
    for key, rows in sorted(cohorts.items()):
        reasons = comparison_reasons(rows, contexts, artifact["label_context"])
        if len(rows) < plan.k:
            reasons.append("fewer_candidates_than_k")
        if reasons:
            reports.append(
                dict(context=list(key), status="blocked", reasons=reasons, count=len(rows))
            )
            continue
        original = {row["sample_id"]: sign * row["prediction"] for row in rows}
        reduced = {name: sign * alternate[name] for name in original}
        before = sorted(original, key=lambda name: (original[name], name))
        after = sorted(reduced, key=lambda name: (reduced[name], name))
        before_near = {
            name
            for name in before
            if original[name] <= original[before[plan.k - 1]] + plan.degeneracy
        }
        after_near = {
            name for name in after if reduced[name] <= reduced[after[plan.k - 1]] + plan.degeneracy
        }
        before_top = set(before[: plan.k])
        after_top = set(after[: plan.k])
        for name in before:
            all_materials.append(contexts[name].material_id)
            membership_changes.append(float((name in before_near) != (name in after_near)))
            top_k_changes.append(float((name in before_top) != (name in after_top)))
        rank_r = None
        if len(set(original.values())) > 1 and len(set(reduced.values())) > 1:
            rank_r = float(spearmanr(list(original.values()), list(reduced.values())).statistic)
        reports.append(
            dict(
                context=list(key),
                status="descriptive",
                count=len(rows),
                top_k_before=before[: plan.k],
                top_k_after=after[: plan.k],
                top_k_changed=before_top != after_top,
                near_degenerate_before=sorted(before_near),
                near_degenerate_after=sorted(after_near),
                near_degenerate_changed=before_near != after_near,
                boundary_tied_before=plan.k < len(before)
                and original[before[plan.k - 1]] == original[before[plan.k]],
                boundary_tied_after=plan.k < len(after)
                and reduced[after[plan.k - 1]] == reduced[after[plan.k]],
                spearman=rank_r,
                ranked_inputs_sha256=digest([original, reduced]),
            )
        )
    repeats, level, seed = bootstrap

    def material_interval(changes):
        report = paired_effect(
            changes, all_materials, repeats, level, [seed, 149], "candidate_ranking"
        )
        report["fraction_changed"] = report.pop("delta_group_mae")
        return report

    return dict(
        cohorts=reports,
        removed_features=plan.removed_features,
        unit=artifact["target"]["unit"],
        k=plan.k,
        degeneracy=plan.degeneracy,
        direction=plan.direction,
        tie_break="Sample ID for fixed-size top-k. Near-degenerate sets include all boundary ties.",
        missing_context_candidates=len(records) - sum(len(rows) for rows in cohorts.values()),
        material_membership_change=material_interval(membership_changes),
        material_top_k_membership_change=material_interval(top_k_changes),
        estimand="Equal-material mean of fixed-pool membership flips. Bootstrap holds models and thresholds fixed.",
    )
