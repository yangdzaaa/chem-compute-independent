"""Pairwise attributions and sensitivity of model-based candidate screening."""

from collections import defaultdict
from math import fsum, isfinite
from typing import Literal

from pydantic import Field, model_validator

from chem_compute_ml.electrochemical_dataset import TARGET_COLUMN
from chem_compute_ml.feature_explanation_statistics import paired_effect
from chem_compute_ml.grouped_regression import _Record
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.regression_acquisition import _pareto_ranks


class CandidateContext(_Record):
    material_id: str
    parent_id: str
    rotation_group: str | None = Field(default=None, min_length=1)
    composition: str
    species: str
    coverage_ml: float = Field(gt=0)
    reference: str
    settings_hash: str
    element: str | None = Field(
        default=None,
        description="Declared element for coverage against the regression training split.",
    )


class CandidatePair(_Record):
    left: str
    right: str
    require_shared_parent: bool = Field(
        default=False,
        description="Require independent calculation identities and a matrix-linked shared parent for a context-matched comparison.",
    )


class DescriptorRatio(_Record):
    numerator: str
    denominator: str
    minimum_abs_denominator: float = Field(gt=0)
    same_unit_only: bool = Field(
        default=False,
        description="Only report ratios with matching declared units. No unit conversion is applied.",
    )


class CandidateRanking(_Record):
    removed_features: list[str] | None = Field(default=None, min_length=1, max_length=128)
    feature_families: dict[str, list[str]] | None = Field(
        default=None,
        min_length=1,
        max_length=8,
        description="Named alternatives to refit after removing each family from the same training split.",
    )
    k: int = Field(ge=1, le=1000)
    degeneracy: float = Field(ge=0)
    direction: Literal["lower", "higher"] = "lower"

    @model_validator(mode="after")
    def check_families(self):
        if (self.removed_features is None) == (self.feature_families is None):
            raise ValueError("candidate_ranking_requires_one_ablation_mode")
        families = self.feature_families or {"": self.removed_features}
        for name, columns in families.items():
            if (self.feature_families and (not name.strip() or len(name) > 80)) or (
                not 1 <= len(columns) <= 128 or len(set(columns)) != len(columns)
            ):
                raise ValueError("invalid_candidate_ranking_removed_features")
        if len({frozenset(columns) for columns in families.values()}) != len(families):
            raise ValueError("duplicate_candidate_ranking_feature_families")
        return self


class CandidateModelObjective(_Record):
    """One pinned final model used as a ranking objective."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
    artifact: dict
    expected_artifact_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    direction: Literal["lower", "higher"] = "lower"
    objective_label: str | None = Field(default=None, max_length=160)


class MultiModelRanking(_Record):
    """Compare pinned targets with Pareto ranks and no cross-unit scalarization."""

    models: list[CandidateModelObjective] = Field(min_length=2, max_length=8)
    k: int = Field(ge=1, le=1000)
    degeneracy: float = Field(ge=0)
    require_shared_reference: bool = True

    @model_validator(mode="after")
    def check_models(self):
        names = [model.name for model in self.models]
        if len(set(names)) != len(names):
            raise ValueError("multi_model_objective_names_must_be_unique")
        return self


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
    reasons = comparison_reasons([left, right], contexts, artifact)
    identity = _pair_identity(left["source"], right["source"])
    if identity["duplicate_calculation_fields"]:
        reasons.append("repeated_candidate_calculation")
    if pair.require_shared_parent and identity["status"] != "source_linked_shared_parent":
        reasons.append("shared_parent_unverified")
    if "prediction" not in left or "prediction" not in right:
        return dict(
            left=pair.left,
            right=pair.right,
            direction="right_minus_left",
            status=(
                "withheld_descriptor_support"
                if "descriptor_support_incomplete" in reasons else "withheld_element_support"
            ),
            comparability_reasons=reasons,
            unit=artifact["target"]["unit"],
            training_reference=artifact["label_context"],
            training_label_basis=training_label_basis(artifact),
            identity=identity,
            evidence=evidence,
        )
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
        training_label_basis=training_label_basis(artifact),
        training_median=artifact["training_median"],
        identity=identity,
        coverage={
            key: contexts[key].coverage_ml for key in (pair.left, pair.right) if key in contexts
        },
        evidence=evidence,
        descriptor_ratios=[
            dict(
                numerator=ratio.numerator,
                denominator=ratio.denominator,
                unit="1" if columns[ratio.numerator] == columns[ratio.denominator]
                else f"({columns[ratio.numerator]})/({columns[ratio.denominator]})",
                left=values[pair.left],
                right=values[pair.right],
            )
            for ratio, values in ratios
        ],
        scientific_qualification="not_assessed",
    )


def _pair_identity(left, right):
    keys = ("source_sha256", "task_id")
    repeats = [key for key in keys if left.get(key) and left[key] == right.get(key)]
    distinct = not repeats and all(left.get(key) and right.get(key) for key in keys)
    parents = [source.get("matrix_parent_id") for source in (left, right)]
    substrates = [source.get("matrix_substrate_id") for source in (left, right)]
    if repeats:
        status = "repeated_calculation"
    elif all(parents) and all(substrates):
        if parents[0] != parents[1] or substrates[0] != substrates[1]:
            status = "different_source_linked_parents"
        else:
            status = "source_linked_shared_parent" if distinct else "calculation_identity_incomplete"
    elif left.get("parent_id") and left.get("parent_id") == right.get("parent_id"):
        status = "declared_shared_parent"
    else:
        status = "shared_parent_unverified"
    return dict(
        status=status,
        matrix_parent_ids=parents,
        matrix_substrate_ids=substrates,
        source_linked_identifiers=bool(all(parents) and all(substrates)),
        parent_structure_verified=False,
        duplicate_calculation_fields=repeats,
    )


def training_label_basis(artifact):
    target = artifact["target"]
    if target["source"] == "vasp.final_energy.v1" and target["name"] == "delta_e_ev":
        basis = "electronic_adsorption_energy"
    elif target["name"] == TARGET_COLUMN:
        basis = "thermal_reference_unverified"
    else:
        basis = "declared_regression_target"
    return dict(target=target, basis=basis)


def _composition_key(value):
    from ase.formula import Formula

    try:
        return Formula(value, strict=True).format("hill")
    except ValueError:
        return value


def comparison_reasons(records, contexts, artifact):
    reasons = []
    training_reference = artifact["label_context"]
    declared = [contexts.get(row["sample_id"]) for row in records]
    if None in declared:
        reasons.append("candidate_context_incomplete")
    else:
        if len({_composition_key(row.composition) for row in declared}) != 1:
            reasons.append("heterogeneous_composition")
        for field in ("species", "coverage_ml", "settings_hash", "reference"):
            if len({getattr(row, field) for row in declared}) != 1:
                reasons.append(f"heterogeneous_{field}")
        if not training_reference or any(
            row.reference != training_reference["reference"]
            or row.settings_hash != training_reference["settings_hash"]
            for row in declared
        ):
            reasons.append("training_reference_mismatch")
    if artifact["target"]["name"] == TARGET_COLUMN:
        reasons.append("training_thermal_reference_unverified")
    if any(row["domain"]["status"] != "inside" for row in records):
        reasons.append("descriptor_support_incomplete")
    if any(row.get("element_support", {}).get("status") == "unseen_in_fit" for row in records):
        reasons.append("element_outside_training_coverage")
    return reasons


def ratio_evidence(request, vectors, columns):
    index = {name: i for i, name in enumerate(columns)}
    result = []
    for ratio in request:
        if {ratio.numerator, ratio.denominator} - index.keys():
            raise ValueError("unknown_ratio_descriptor")
        num, den = index[ratio.numerator], index[ratio.denominator]
        compatible = columns[ratio.numerator] == columns[ratio.denominator]
        values = {}
        for sample, vector in vectors.items():
            if ratio.same_unit_only and not compatible:
                values[sample] = dict(value=None, reason="descriptor_units_differ")
            elif abs(vector[den]) < ratio.minimum_abs_denominator:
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


def _near_degenerate_groups(order, scores, tolerance):
    groups = []
    start = 0
    for stop in range(1, len(order) + 1):
        if stop < len(order) and scores[order[stop]] - scores[order[start]] <= tolerance:
            continue
        if stop - start > 1:
            groups.append(
                dict(
                    first_rank=start + 1,
                    last_rank=stop,
                    sample_ids=order[start:stop],
                    span=scores[order[stop - 1]] - scores[order[start]],
                )
            )
        start = stop
    return groups


def _ranking_boundary(order, scores, k, tolerance):
    if not order or k > len(order):
        return dict(
            gap=None,
            near_boundary=list(order),
            near_boundary_count=len(order),
            status="insufficient_candidates",
        )
    cutoff = scores[order[k - 1]]
    if k == len(order):
        return dict(gap=None, near_boundary=[], near_boundary_count=0, status="whole_pool_selected")
    gap = scores[order[k]] - cutoff
    near = [name for name in order if abs(scores[name] - cutoff) <= tolerance]
    return dict(
        gap=gap,
        near_boundary=near,
        near_boundary_count=len(near),
        status="within_degeneracy_tolerance" if gap <= tolerance else "separated",
    )


def ranking_report(plan, records, contexts, artifact, fit_alternates):
    families = plan.feature_families or {"": plan.removed_features}
    cohorts = defaultdict(list)
    for row in records.values():
        context = contexts.get(row["sample_id"])
        if context:
            key = (
                _composition_key(context.composition),
                context.species,
                context.coverage_ml,
                context.reference,
                context.settings_hash,
            )
            cohorts[key].append(row)
    prepared = []
    sign = 1 if plan.direction == "lower" else -1
    for key, rows in sorted(cohorts.items()):
        reasons = comparison_reasons(rows, contexts, artifact)
        if len(rows) < plan.k:
            reasons.append("fewer_candidates_than_k")
        if reasons:
            prepared.append(
                (dict(context=list(key), status="blocked", reasons=reasons, count=len(rows)), None)
            )
            continue
        original = {row["sample_id"]: sign * row["prediction"] for row in rows}
        before = sorted(original, key=lambda name: (original[name], name))
        prepared.append(
            (
                dict(
                    context=list(key),
                    status="descriptive",
                    count=len(rows),
                    top_k_before=before[: plan.k],
                    near_degenerate_groups_before=_near_degenerate_groups(
                        before, original, plan.degeneracy
                    ),
                    boundary_tied_before=plan.k < len(before)
                    and original[before[plan.k - 1]] == original[before[plan.k]],
                    boundary_before=_ranking_boundary(before, original, plan.k, plan.degeneracy),
                ),
                original,
            )
        )
    missing = len(records) - sum(len(rows) for rows in cohorts.values())
    eligible = {
        name: records[name]["prediction"]
        for _, scores in prepared if scores is not None
        for name in scores
    }
    alternates, bootstrap, fits = fit_alternates(plan, eligible)
    reports = {
        name: dict(
            _rank_alternative(
                plan, prepared, alternates[name], contexts, artifact, bootstrap, columns, missing, sign
            ),
            scoring=dict(eligible_candidates=len(eligible), fit_executed=fits[name]),
        )
        for name, columns in families.items()
    }
    if plan.removed_features is not None:
        return reports[""]
    return dict(
        feature_families=reports,
        unit=artifact["target"]["unit"],
        training_reference=artifact["label_context"],
        scientific_qualification="not_assessed",
    )


def _objective_order(values, direction):
    sign = 1 if direction == "lower" else -1
    return sorted(values, key=lambda name: (sign * values[name], name))


def _rank_map(order):
    return {name: rank for rank, name in enumerate(order, start=1)}


def multi_model_report(
    plan,
    vectors,
    contexts,
    primary_artifact,
    predict_fn,
    contribution_fn,
    candidate_input=None,
):
    """Build a fixed-pool multi-objective report from independently pinned artifacts.

    Every objective retains its target unit and reference. Pareto ranks use oriented
    numeric values and never combine quantities with different physical units.
    """
    from scipy.stats import spearmanr

    sample_ids = list(vectors)
    primary_features = primary_artifact.get("features")
    failures = {}
    models = {}
    successful = []
    for objective in plan.models:
        try:
            artifact = objective.artifact
            if digest(artifact) != objective.expected_artifact_sha256:
                raise ValueError("multi_model_artifact_digest_mismatch")
            if artifact.get("features") != primary_features:
                raise ValueError("multi_model_feature_contract_mismatch")
            matrix_spec = artifact.get("matrix_spec")
            if matrix_spec is not None:
                if not candidate_input or candidate_input.get("matrix_spec") != matrix_spec:
                    raise ValueError("multi_model_matrix_contract_mismatch")
                query = {
                    key: value for key, value in candidate_input.items() if key != "matrix_spec"
                }
            else:
                query = dict(
                    operation="predict_grouped_v1",
                    artifact=artifact,
                    expected_sha256=objective.expected_artifact_sha256,
                    features=artifact["features"],
                    candidates=[
                        dict(sample_id=sample_id, values=vectors[sample_id])
                        for sample_id in sample_ids
                    ],
                )
            query.update(
                artifact=artifact,
                expected_sha256=objective.expected_artifact_sha256,
            )
            predicted = predict_fn(query)
            rows = {row["sample_id"]: row for row in predicted["predictions"]}
            if set(rows) != set(sample_ids):
                raise ValueError("multi_model_prediction_membership_mismatch")
            domains = {row["sample_id"]: row for row in predicted.get("domain", [])}
            contributions = {}
            if artifact.get("trees") is not None:
                for sample_id in sample_ids:
                    row = rows[sample_id]
                    contribution = contribution_fn(
                        artifact["trees"], vectors[sample_id], row["prediction"]
                    )
                    terms = contribution.get("contributions")
                    if isinstance(terms, list):
                        contribution["contributions"] = dict(
                            zip(
                                (feature["name"] for feature in artifact["features"]),
                                terms,
                                strict=True,
                            )
                        )
                    contributions[sample_id] = contribution
            elif len(sample_ids) <= 32:
                local = predict_fn(query | {"local_sample_ids": sample_ids}).get(
                    "local_attribution", []
                )
                contributions = {row["sample_id"]: row for row in local}
            target = artifact.get("target")
            reference = artifact.get("label_context")
            if not isinstance(target, dict) or not target.get("unit") or not reference:
                raise ValueError("multi_model_target_reference_missing")
            models[objective.name] = dict(
                name=objective.name,
                objective_label=objective.objective_label or target.get("name"),
                direction=objective.direction,
                target=target,
                label_reference=reference,
                artifact_sha256=objective.expected_artifact_sha256,
                dataset_sha256=(artifact.get("dataset_version") or {}).get("sha256"),
                model_family=artifact.get("model_family", "random_forest"),
                holdout=dict(
                    leave_out_by=artifact.get("leave_out_by"),
                    held_out_categories=artifact.get("held_out_categories", []),
                ),
                selected_features=artifact.get("selected_features", []),
                feature_contract=artifact.get("features", []),
                predictions={sample_id: rows[sample_id] for sample_id in sample_ids},
                domains=domains,
                contributions=contributions,
                contribution_status=(
                    "checked" if len(contributions) == len(sample_ids)
                    else "limited_to_32_local_samples"
                    if len(sample_ids) > 32 else "unavailable"
                ),
            )
            successful.append(objective.name)
        except (IndexError, KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
            failures[objective.name] = dict(status="failed", reason=str(exc)[:180])

    if len(successful) < 2:
        return dict(
            status="single_objective_only",
            successful_models=successful,
            failed_models=failures,
            scientific_qualification="not_assessed",
            applicability="At least two valid pinned objectives are required for a Pareto comparison.",
        )

    shared_references = {
        name: models[name]["label_reference"] for name in successful
    }
    references_match = len({digest(value) for value in shared_references.values()}) == 1
    units = {name: models[name]["target"]["unit"] for name in successful}
    model_records = []
    for sample_id in sample_ids:
        scores = {}
        domains = {}
        all_supported = True
        for name in successful:
            model = models[name]
            row = model["predictions"][sample_id]
            domain = model["domains"].get(sample_id, {"status": "unverified"})
            scores[name] = float(row["prediction"])
            domains[name] = domain
            all_supported &= domain.get("status") == "inside"
        model_records.append(
            dict(sample_id=sample_id, scores=scores, domains=domains, all_supported=all_supported)
        )

    eligible = [row for row in model_records if row["all_supported"]]
    by_model = {name: {row["sample_id"]: row["scores"][name] for row in eligible} for name in successful}
    rank_maps = {name: _rank_map(_objective_order(scores, next(
        item.direction for item in plan.models if item.name == name
    ))) for name, scores in by_model.items()}
    objective_info = {}
    for name in successful:
        direction = next(item.direction for item in plan.models if item.name == name)
        order = _objective_order(by_model[name], direction)
        objective_info[name] = dict(
            target=models[name]["target"],
            unit=models[name]["target"]["unit"],
            label_reference=models[name]["label_reference"],
            direction=direction,
            top_k=order[: plan.k],
            boundary=_ranking_boundary(order, by_model[name], plan.k, plan.degeneracy),
            rank_by_sample=rank_maps[name],
            contribution_status=models[name]["contribution_status"],
        )
    objective_conflicts = []
    names = successful
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            common = [sample_id for sample_id in rank_maps[left] if sample_id in rank_maps[right]]
            left_values = [rank_maps[left][sample_id] for sample_id in common]
            right_values = [rank_maps[right][sample_id] for sample_id in common]
            correlation = None
            if len(set(left_values)) > 1 and len(set(right_values)) > 1:
                correlation = float(spearmanr(left_values, right_values).statistic)
            disagreements = sum(
                (left_values[i] - left_values[j]) * (right_values[i] - right_values[j]) < 0
                for i in range(len(common)) for j in range(i + 1, len(common))
            )
            pairs = len(common) * (len(common) - 1) // 2
            objective_conflicts.append(dict(
                left=left, right=right, common_candidates=len(common),
                spearman=correlation,
                order_disagreement_fraction=disagreements / pairs if pairs else None,
                top_k_overlap=len(set(objective_info[left]["top_k"]) & set(objective_info[right]["top_k"])),
                status="conflicting" if disagreements else "concordant",
            ))

    directions = {
        name: next(item.direction for item in plan.models if item.name == name)
        for name in successful
    }
    pareto = {}
    if references_match or not plan.require_shared_reference:
        pareto_values = [
            [row["scores"][name] if directions[name] == "lower" else -row["scores"][name] for name in names]
            for row in eligible
        ]
        pareto = _pareto_ranks([row["sample_id"] for row in eligible], pareto_values)
    grouped = defaultdict(list)
    for row in eligible:
        context = contexts.get(row["sample_id"])
        key = (
            _composition_key(context.composition), context.species, context.coverage_ml,
            context.reference, context.settings_hash,
        ) if context else ("unverified",)
        grouped[key].append(row)
    cohorts = []
    for key, cohort_rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        cohort_scores = {
            name: {row["sample_id"]: row["scores"][name] for row in cohort_rows}
            for name in names
        }
        cohort_objectives = {}
        for name in names:
            order = _objective_order(cohort_scores[name], directions[name])
            cohort_objectives[name] = dict(
                top_k=order[: plan.k],
                boundary=_ranking_boundary(order, cohort_scores[name], plan.k, plan.degeneracy),
                unit=units[name],
            )
        cohort_values = [
            [row["scores"][name] if directions[name] == "lower" else -row["scores"][name] for name in names]
            for row in cohort_rows
        ]
        cohort_pareto = _pareto_ranks(
            [row["sample_id"] for row in cohort_rows], cohort_values
        ) if references_match or not plan.require_shared_reference else {}
        cohorts.append(dict(
            context=list(key),
            count=len(cohort_rows),
            status="descriptive" if len(cohort_rows) >= plan.k else "blocked",
            reason=None if len(cohort_rows) >= plan.k else "fewer_candidates_than_k",
            objectives=cohort_objectives,
            pareto_front_ids=sorted(sample_id for sample_id, rank in cohort_pareto.items() if rank == 0),
            eligible_ids=[row["sample_id"] for row in cohort_rows],
        ))
    for row in model_records:
        row["objective_scores"] = {
            name: dict(
                prediction=row["scores"][name],
                unit=objective_info[name]["unit"],
                rank=rank_maps[name].get(row["sample_id"]),
                domain=row["domains"][name],
            ) for name in names
        }
        row["pareto_rank"] = pareto.get(row["sample_id"])
        row["internal_contributions"] = {
            name: models[name]["contributions"].get(row["sample_id"])
            for name in names
            if row["sample_id"] in models[name]["contributions"]
        }
        row["status"] = "eligible" if row["all_supported"] else "outside_objective_support"
        row.pop("scores")
        row.pop("domains")
        row.pop("all_supported")

    return dict(
        status="descriptive" if references_match else "target_reference_conflict",
        models={name: {
            key: value for key, value in model.items()
            if key not in {"predictions", "domains", "contributions"}
        } for name, model in models.items()},
        failed_models=failures,
        records=model_records,
        records_sha256=digest(model_records),
        eligible_candidates=len(eligible),
        excluded_candidates=len(model_records) - len(eligible),
        objective_conflicts=objective_conflicts,
        cohorts=cohorts,
        objectives=objective_info,
        pareto_front_ids=sorted(sample_id for sample_id, rank in pareto.items() if rank == 0),
        aggregation="pareto_only_no_unit_conversion",
        common_label_reference=shared_references if references_match else None,
        target_units=units,
        feature_association=dict(
            shared_feature_contract=all(
                models[name]["feature_contract"] == models[names[0]]["feature_contract"]
                for name in names
            ),
            selected_features={name: models[name]["selected_features"] for name in names},
            correlated_features="Use each objective's training-fold correlation groups. Cross-objective contributions are not causal.",
        ),
        stability=dict(
            grouping="Connected material context; rows outside any objective support are excluded from Pareto ranks.",
            near_degeneracy="Per-objective boundary gaps use each target's declared units.",
            holdout_models={name: models[name]["artifact_sha256"] for name in names},
            holdout_axes={name: models[name]["holdout"] for name in names},
            interpretation="Cross-model rank conflicts are descriptive unless the artifacts use the same held-out grouping and label reference.",
        ),
        scientific_qualification="not_assessed",
        applicability="Model behavior on the supplied candidate pool. Cross-target physical trade-offs and external accuracy require independent labels.",
    )


def _rank_alternative(
    plan, prepared, alternate, contexts, artifact, bootstrap, columns, missing, sign
):
    from scipy.stats import spearmanr

    reports = []
    all_materials, membership_changes, top_k_changes = [], [], []
    for cohort, original in prepared:
        if original is None:
            reports.append(cohort)
            continue
        reduced = {name: sign * alternate[name] for name in original}
        after = sorted(reduced, key=lambda name: (reduced[name], name))
        boundary = original[cohort["top_k_before"][-1]]
        before_near = {
            name for name, score in original.items() if score - boundary <= plan.degeneracy
        }
        after_near = {
            name for name in after if reduced[name] - reduced[after[plan.k - 1]] <= plan.degeneracy
        }
        before_top = set(cohort["top_k_before"])
        after_top = set(after[: plan.k])
        for name in original:
            all_materials.append(contexts[name].material_id)
            membership_changes.append(float((name in before_near) != (name in after_near)))
            top_k_changes.append(float((name in before_top) != (name in after_top)))
        rank_r = None
        if len(set(original.values())) > 1 and len(set(reduced.values())) > 1:
            rank_r = float(spearmanr(list(original.values()), list(reduced.values())).statistic)
        reports.append(
            dict(
                **cohort,
                top_k_after=after[: plan.k],
                top_k_changed=before_top != after_top,
                near_degenerate_before=sorted(before_near),
                near_degenerate_after=sorted(after_near),
                near_degenerate_changed=before_near != after_near,
                near_degenerate_groups_after=_near_degenerate_groups(
                    after, reduced, plan.degeneracy
                ),
                boundary_tied_after=plan.k < len(after)
                and reduced[after[plan.k - 1]] == reduced[after[plan.k]],
                boundary_after=_ranking_boundary(after, reduced, plan.k, plan.degeneracy),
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
        removed_features=columns,
        unit=artifact["target"]["unit"],
        k=plan.k,
        degeneracy=plan.degeneracy,
        direction=plan.direction,
        tie_break="Sample ID for fixed-size top-k. Near-degenerate sets include all boundary ties.",
        grouping="Best remaining score anchors each group. Groups contain at least two candidates and span at most the tolerance.",
        composition_scope="Declared composition. Chemical formulas preserve atom counts and use Hill ordering.",
        missing_context_candidates=missing,
        material_membership_change=material_interval(membership_changes),
        material_top_k_membership_change=material_interval(top_k_changes),
        estimand="Equal-material mean of fixed-pool membership flips. Bootstrap holds models and thresholds fixed.",
        order_uncertainty="Boundary gaps describe fitted scores. Marginal prediction intervals do not establish a simultaneous ranking interval.",
    )
