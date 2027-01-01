"""Select candidates and bind their labels for the next grouped training round."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from itertools import groupby
from math import isfinite
from typing import TYPE_CHECKING, Literal

from chem_compute_core.runtime_support import JsonDict
from pydantic import Field, model_validator

from chem_compute_ml.acquisition_continuation import (
    AcquisitionContinuation,
    NextRound,
    check_history,
)
from chem_compute_ml.candidate_eligibility import (
    ExactIdentifier,
    GroupKey,
    is_identifier,
    verified_identifier,
)
from chem_compute_ml.grouped_regression import (
    MISSING_GROUP_LABELS,
    GroupedRegression,
    _dataset_version,
    _Record,
    missing_group_label,
    timestamp,
)
from chem_compute_ml.split_calibration import components

if TYPE_CHECKING:
    from chem_compute_ml.multiobjective_regression import (
        MultiobjectiveFeedback,
        MultiobjectiveSelection,
    )

MANUAL = "manual_selection_v1"
JOINT_MANUAL = "multiobjective_manual_selection_v1"
MULTIOBJECTIVE_METHODS = ("multiobjective_pareto_v1", "multiobjective_botorch_qlognehvi_v1", JOINT_MANUAL)


class AcquisitionRow(_Record):
    sample_id: ExactIdentifier
    material_id: GroupKey
    parent_id: GroupKey
    rotation_group: GroupKey
    cost: int = Field(ge=1)
    species: str | None = None
    element: str | None = None
    material_class: str | None = None

    @property
    def split(self):
        return "candidate"


class BayesianSelection(_Record):
    direction: Literal["minimize", "maximize"]
    length_scale: float = Field(default=0.5, gt=0, le=10)
    noise_variance: float = Field(default=0.01, ge=1e-5, le=1)


class AcquisitionConstraints(_Record):
    """Hard candidate constraints evaluated before Pareto ranking or GP scoring."""

    max_cost: int | None = Field(default=None, ge=1)
    min_prediction: float | None = None
    max_prediction: float | None = None
    max_tree_std: float | None = Field(default=None, ge=0)
    require_inside_domain: bool = False
    allowed_elements: list[str] = Field(default_factory=list, max_length=128)
    allowed_species: list[str] = Field(default_factory=list, max_length=128)
    allowed_material_classes: list[str] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def validate_bounds(self):
        if (
            self.min_prediction is not None
            and self.max_prediction is not None
            and self.min_prediction > self.max_prediction
        ):
            raise ValueError("acquisition_prediction_constraint_bounds_reversed")
        for field in ("allowed_elements", "allowed_species", "allowed_material_classes"):
            values = getattr(self, field)
            if len(values) != len(set(values)):
                raise ValueError(f"acquisition_duplicate_constraint_values:{field}")
        return self


class Acquisition(_Record):
    rows: list[AcquisitionRow] = Field(min_length=1)
    count: int = Field(ge=1)
    budget: int = Field(ge=1)
    cost_unit: ExactIdentifier
    continuation: AcquisitionContinuation | None = Field(default=None, exclude_if=lambda value: value is None)
    exclude_candidates: list[ExactIdentifier] = Field(default_factory=list, exclude_if=lambda value: not value)
    manual_sample_ids: list[ExactIdentifier] = Field(
        default_factory=list, min_length=1, exclude_if=lambda value: not value,
        description="Exact ordered choices this round only; no automatic additions or substitutions.",
    )
    diversity_weight: float = Field(ge=0, le=1)
    outside: Literal["explore", "exclude"]
    constraints: AcquisitionConstraints | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    predicted_at: str | None = None
    selection_mode: Literal["greedy", "pareto", "bayesian"] = Field(
        default="greedy", exclude_if=lambda value: value == "greedy"
    )
    bayesian: BayesianSelection | None = Field(default=None, exclude_if=lambda value: value is None)
    objectives: dict[
        Literal["prediction", "tree_std", "cost"], Literal["minimize", "maximize"]
    ] = Field(default_factory=dict, exclude_if=lambda value: not value)
    front_verification: Literal["botorch", "optuna"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_selection(self):
        if (self.selection_mode == "bayesian") != (self.bayesian is not None):
            raise ValueError("acquisition_bayesian_mode_and_options_must_match")
        if self.bayesian:
            if len(self.rows) > 10000:
                raise ValueError("acquisition_bayesian_maximum_10000_rows")
            if any(row.cost > 2**53 for row in self.rows):
                raise ValueError("acquisition_bayesian_cost_exceeds_exact_float_range")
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
    if scores.shape[1] == 2:
        ordinates = {value: i for i, value in enumerate(sorted(set(scores[:, 1])), start=1)}
        prefix_max = [-1] * (len(ordinates) + 1)
        result = {}
        for point, tied in groupby(order, key=lambda i: tuple(scores[i])):
            i = ordinates[point[1]]
            rank = -1
            while i:
                rank = max(rank, prefix_max[i])
                i -= i & -i
            rank += 1
            for original in tied:
                result[keys[original]] = rank
            i = ordinates[point[1]]
            while i < len(prefix_max):
                prefix_max[i] = max(prefix_max[i], rank)
                i += i & -i
        return result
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


def bayesian_reference(batch, dataset_version):
    """Use one actual train observation nearest each group's descriptor center."""
    import numpy as np

    from chem_compute_ml.matrix_regression import digest

    train = [row for row in batch.rows if row.split in (None, "train")]
    groups = defaultdict(list)
    for group_id, row in zip(components(train), train, strict=True):
        groups[group_id].append(row)
    if not 4 <= len(groups) <= 256:
        raise ValueError("bayesian_reference_requires_4_to_256_training_groups")
    values = np.asarray([row.values for row in train])
    center, scale = np.median(values, axis=0), np.ptp(values, axis=0)
    scale[scale == 0] = 1
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("invalid_bayesian_descriptor_reference")
    representatives = []
    for group in groups.values():
        vectors = np.asarray([row.values for row in group])
        distances = np.linalg.norm((vectors - np.median(vectors, axis=0)) / scale, axis=1)
        row = min(zip(distances, group, strict=True), key=lambda item: (item[0], item[1].sample_id))[1]
        representatives.append(
            dict(sample_id=row.sample_id, source_sha256=row.source_sha256, values=row.values, label=row.label)
        )
    reference = dict(
        representatives=sorted(representatives, key=lambda row: row["sample_id"]),
        center=center.tolist(), scale=scale.tolist(),
        train_partition=dataset_version["partitions"]["train" if batch.coverage else "grouped_cv"],
        scope="One observed representative per connected training group.",
    )
    return reference | {"sha256": digest(reference)}


def _validated_bayesian_reference(artifact):
    import numpy as np

    from chem_compute_ml.matrix_regression import digest

    reference = artifact.get("bayesian_reference")
    if not reference:
        raise ValueError("acquisition_bayesian_requires_exported_training_reference")
    partition = artifact["dataset_version"]["partitions"]
    if (
        digest({k: v for k, v in reference.items() if k != "sha256"}) != reference["sha256"]
        or reference["train_partition"] != partition.get("train", partition.get("grouped_cv"))
    ):
        raise ValueError("acquisition_bayesian_reference_mismatch")
    rows = reference["representatives"]
    ids = [row["sample_id"] for row in rows]
    if (
        not 4 <= len(ids) <= 256 or len(set(ids)) != len(ids)
        or not set(ids) <= set(artifact["seen"]["sample_id"])
    ):
        raise ValueError("invalid_bayesian_representatives")
    center, scale = np.asarray(reference["center"]), np.asarray(reference["scale"])
    column_count = len(artifact["features"])
    train = np.asarray([row["values"] for row in rows])
    if (
        center.shape != (column_count,) or scale.shape != (column_count,)
        or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0)
        or train.shape != (len(rows), column_count) or not np.isfinite(train).all()
    ):
        raise ValueError("invalid_bayesian_descriptor_reference")
    return reference


def _fixed_gp(train, labels, options):
    import torch
    from botorch.models import SingleTaskGP
    from gpytorch.kernels import RBFKernel
    from gpytorch.means import ZeroMean

    target = torch.as_tensor(labels[:, None], dtype=torch.float64, device="cpu")
    kernel = RBFKernel().to(target)
    kernel.lengthscale = target.new_tensor(options.length_scale)
    return SingleTaskGP(
        torch.as_tensor(train, dtype=torch.float64, device="cpu"), target,
        train_Yvar=torch.full_like(target, options.noise_variance),
        covar_module=kernel, mean_module=ZeroMean(), outcome_transform=None,
    ).eval()


def _bayesian_scores(artifact, options, keys, vectors, costs):
    from importlib.metadata import version

    import numpy as np

    reference = _validated_bayesian_reference(artifact)
    rows = reference["representatives"]
    if not keys:
        return {}, dict(training_groups=len(rows), reference_sha256=reference["sha256"])
    try:
        import torch
        from botorch.acquisition.analytic import LogExpectedImprovement
    except (ImportError, OSError) as exc:
        raise ValueError("acquisition_bayesian_requires_botorch") from exc
    y = np.asarray([row["label"] for row in rows])
    if not np.isfinite(y).all() or not np.std(y) > 0:
        raise ValueError("bayesian_reference_requires_label_variation")
    center, scale = np.asarray(reference["center"]), np.asarray(reference["scale"])
    column_count = len(artifact["features"])
    train = np.asarray([row["values"] for row in rows])
    candidates = np.asarray([vectors[key] for key in keys])
    if candidates.shape != (len(keys), column_count) or not np.isfinite(candidates).all():
        raise ValueError("invalid_bayesian_descriptor_reference")
    dtype = torch.float64
    target = (y - y.mean()) / y.std()
    gp = _fixed_gp((train - center) / scale, target, options)
    maximize = options.direction == "maximize"
    improvement = LogExpectedImprovement(
        gp, best_f=(target.max() if maximize else target.min()), maximize=maximize
    )
    with torch.no_grad():
        scores = np.concatenate([
            improvement(torch.tensor((chunk - center) / scale, dtype=dtype, device="cpu")[:, None, :])
            .numpy()
            for chunk in np.array_split(candidates, (len(keys) + 255) // 256)
        ])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite_bayesian_acquisition")
    log_efficiency = scores - np.log([costs[key] for key in keys])
    weights = np.exp(log_efficiency - log_efficiency.max())
    return dict(zip(keys, weights.tolist(), strict=True)), dict(
        training_groups=len(rows), reference_sha256=reference["sha256"],
        backend="botorch", version=version("botorch"),
        dependencies={name: version(name) for name in ("gpytorch", "torch")},
        quantity="Fixed RBF GP log expected improvement per unit cost, standardized target.",
        scope="Single-candidate posterior frozen across batch selection. No calibrated coverage.",
        log_expected_improvement=dict(zip(keys, scores.tolist(), strict=True)),
    )


def multiobjective_bayesian(selection, models, ids, vectors):
    """Return the incremental acquisition and the data needed to reproduce it."""
    from importlib.metadata import version

    import numpy as np

    references = {
        name: _validated_bayesian_reference(item["artifact"]) for name, item in sorted(models.items())
    }
    rows = {
        name: {row["sample_id"]: row for row in reference["representatives"]}
        for name, reference in references.items()
    }
    shared = sorted(set.intersection(*(set(target) for target in rows.values())))
    if len(shared) < 2:
        raise ValueError("multiobjective_bayesian_requires_two_shared_training_representatives")
    first = next(iter(rows))
    representative = rows[first]
    for target in rows.values():
        for key in shared:
            if any(target[key][field] != representative[key][field] for field in ("source_sha256", "values")):
                raise ValueError(f"multiobjective_bayesian_shared_training_identity_mismatch:{key}")
    baseline = np.asarray([representative[key]["values"] for key in shared])
    all_training = np.asarray([row["values"] for target in rows.values() for row in target.values()])
    center, scale = np.median(all_training, axis=0), np.ptp(all_training, axis=0)
    scale[scale == 0] = 1
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("invalid_bayesian_descriptor_reference")
    opts = selection.bayesian
    parameters, signed_reference, observed = {}, [], []
    for name, target in rows.items():
        labels = np.asarray([row["label"] for row in target.values()])
        location, spread = float(labels.mean()), float(labels.std())
        if not np.isfinite([location, spread]).all() or spread <= 0:
            raise ValueError(f"bayesian_reference_requires_label_variation:{name}")
        direction = 1 if selection.objectives[name].direction == "maximize" else -1
        point = direction * (opts.reference_point[name] - location) / spread
        if not np.isfinite(point):
            raise ValueError(f"multiobjective_bayesian_nonfinite_scaled_reference:{name}")
        signed_reference.append(point)
        observed.append([direction * (target[key]["label"] - location) / spread for key in shared])
        parameters[name] = (
            (np.asarray([row["values"] for row in target.values()]) - center) / scale,
            direction * (labels - location) / spread,
        )
    if not np.any((signed_reference < np.asarray(observed).T).all(axis=1)):
        raise ValueError("multiobjective_bayesian_reference_requires_dominated_point")
    try:
        import torch
        from botorch.acquisition.multi_objective.logei import (
            qLogNoisyExpectedHypervolumeImprovement,
        )
        from botorch.models import ModelListGP
        from botorch.sampling.normal import SobolQMCNormalSampler
    except (ImportError, OSError) as exc:
        raise ValueError("acquisition_bayesian_requires_botorch") from exc

    scaled_candidates = (np.asarray(vectors) - center) / scale
    scaled_baseline = (baseline - center) / scale
    if (
        not np.isfinite(scaled_candidates).all() or not np.isfinite(scaled_baseline).all()
        or any(not np.isfinite(x).all() or not np.isfinite(y).all() for x, y in parameters.values())
    ):
        raise ValueError("invalid_bayesian_scaled_values")
    model = ModelListGP(*(_fixed_gp(x, y, opts) for x, y in parameters.values())).eval()
    candidates = torch.as_tensor(scaled_candidates, dtype=torch.float64)
    index = {key: i for i, key in enumerate(ids)}
    with torch.no_grad():
        acquisition = qLogNoisyExpectedHypervolumeImprovement(
            model=model, ref_point=signed_reference,
            X_baseline=torch.as_tensor(scaled_baseline, dtype=torch.float64),
            sampler=SobolQMCNormalSampler(torch.Size([opts.mc_samples]), seed=opts.seed),
            incremental_nehvi=True, cache_pending=True,
        )

    def scores(pool, selected):
        with torch.no_grad():
            if selected:
                acquisition.set_X_pending(candidates[[index[key] for key in selected]])
            batch = candidates[[index[key] for key in pool]]
            values = torch.cat([acquisition(chunk[:, None, :]) for chunk in batch.split(64)]).numpy()
        if not np.isfinite(values).all():
            raise ValueError("nonfinite_multiobjective_bayesian_acquisition")
        return dict(zip(pool, values.tolist(), strict=True))

    return scores, dict(
        method="botorch_qlognehvi_per_cost_v1", backend="botorch", version=version("botorch"),
        dependencies={name: version(name) for name in ("gpytorch", "torch")},
        shared_training_points=len(shared),
        training_points={name: len(target) for name, target in rows.items()},
        reference_sha256={name: ref["sha256"] for name, ref in references.items()},
        scope="Incremental noisy hypervolume improvement in standardized target coordinates.",
    )


def _missing_identity(row: Mapping[str, object]) -> bool:
    return any(
        not is_identifier(row.get(field))
        for field in ("task_id", "material_id", "parent_id", "rotation_group")
    )


def propose(request, predictions, input_links, domain, scale, center, vectors, context, *, outcomes=None, decisions=None):
    import numpy as np

    from chem_compute_ml.matrix_regression import candidate_metadata_matches, digest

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
    excluded_candidates = set(plan.exclude_candidates)
    if not excluded_candidates <= by_id.keys():
        raise ValueError("acquisition_unknown_exclusion")
    bound_pool = [row.model_dump() | links[row.sample_id] for row in plan.rows]
    pool_digest = digest(bound_pool)
    if plan.continuation:
        plan.continuation.check(
            plan.model_dump(exclude={"rows", "continuation"}), request.expected_sha256, pool_digest,
        )
    # Geometry links independent validation folds. It does not by itself
    # establish a repeated measurement, especially across label conditions.
    scopes = artifact.get("joint_scopes") or {"single": artifact.get("electronic_scope") or {}}
    purposes = [scope.get("purpose_sha256") for scope in scopes.values()]
    held = {sha for scope in scopes.values() for sha in scope.get("held_structures", [])}
    observed = {name: set(scope["training_observations"]) for name, scope in scopes.items()
                if scope.get("purpose_sha256")}
    partial = {}
    observations = {}
    if all(purposes):
        observations = {k: link["electronic_observation_sha256"] for k, link in links.items()}
    reserved = {observations[k] for k in excluded_candidates if k in observations}
    groups = components(
        plan.rows, missing_group_ids=MISSING_GROUP_LABELS, structure_links=observations,
    )
    seen = {field: set(values) for field, values in artifact["seen"].items()}
    prior_structures = seen.pop("structure_sha256", set())
    review = {}
    held_out = set(artifact.get("held_out_categories", []))
    category = artifact.get("leave_out_by")
    if category == "element":
        from ase.data import atomic_numbers
    constraints = plan.constraints
    by_vector = dict(zip(by_id, vectors, strict=True))
    manual = plan.manual_sample_ids
    requested = set(manual)
    eligible = {}
    unavailable: Counter[str] = Counter()
    decisions = decisions or {}
    protected_groups: dict[int, str] = {}
    group_labels = {}
    conflicting_groups = set()
    for group, row in zip(groups, plan.rows, strict=True):
        key = row.sample_id
        before = unavailable.copy() if key in requested or key in decisions else None
        if key in decisions:
            decisions[key].update(cost=row.cost, cost_unit=plan.cost_unit)
        identity = row.model_dump()
        identity.update(links[key])
        metadata = context.get(key, {})
        if not candidate_metadata_matches(identity, metadata):
            raise ValueError("acquisition_candidate_metadata_mismatch:" + key)
        # An incomplete row can still link a known parent or holdout to other rotations.
        replayed = any(
            (identity[field].lower() if field == "source_sha256" else identity[field]) in prior
            for field, prior in seen.items()
        )
        label = identity.get(category)
        protected = bool(category) and (
            missing_group_label(label) or label in held_out
            or (category == "element" and not atomic_numbers.get(label))
        )
        # All linked rows must agree on the training split axis, even if one
        # row is later removed by a cost or applicability-domain constraint.
        if category and not protected and group_labels.setdefault(group, label) != label:
            conflicting_groups.add(group)
        structure = identity.get("structure_sha256")
        observation = observations.get(key)
        if structure in prior_structures:
            # Costs cover the whole package. A target already labelled under
            # this purpose is not a fresh measurement under another alias.
            matches = [name for name, known in observed.items()
                       if identity.get("electronic_observation_sha256") in known]
            if matches and len(matches) < len(scopes) and structure not in held:
                partial[key] = dict(
                    electronic_observation_sha256=identity["electronic_observation_sha256"],
                    labelled=matches, unconfirmed=sorted(scopes.keys() - matches),
                )
            review[key] = (
                "held_structure" if structure in held else
                "partial_observation_and_purpose" if key in partial else
                "same_observation_and_purpose" if matches else
                "different_observation" if observation else "unknown_label_conditions"
            )
        if replayed or protected or structure in held:
            protected_groups.setdefault(group, key)
        if _missing_identity(identity):
            unavailable["missing_identity"] += 1
        elif replayed:
            unavailable["seen_identity"] += 1
        elif protected:
            unavailable["holdout_category_or_missing"] += 1
        elif structure in held:
            unavailable["held_structure"] += 1
        elif review.get(key) in ("same_observation_and_purpose", "partial_observation_and_purpose"):
            unavailable[review[key]] += 1
        elif observation in reserved and key not in excluded_candidates:
            unavailable["same_observation_as_excluded"] += 1
        elif key in excluded_candidates:
            # Keep this row in the component graph for holdout protection, but
            # do not charge it or use it to score either selection strategy.
            unavailable["excluded_candidate"] += 1
        elif plan.outside == "exclude" and domains[key]["status"] != "inside":
            unavailable["outside_or_unverified"] += 1
        elif constraints and constraints.max_cost is not None and row.cost > constraints.max_cost:
            unavailable["constraint_max_cost"] += 1
        elif constraints and constraints.min_prediction is not None and (
            by_id[key]["prediction"] < constraints.min_prediction
        ):
            unavailable["constraint_min_prediction"] += 1
        elif constraints and constraints.max_prediction is not None and (
            by_id[key]["prediction"] > constraints.max_prediction
        ):
            unavailable["constraint_max_prediction"] += 1
        elif constraints and constraints.max_tree_std is not None and (
            by_id[key].get("tree_std") is None
            or by_id[key]["tree_std"] > constraints.max_tree_std
        ):
            unavailable["constraint_max_tree_std"] += 1
        elif constraints and constraints.require_inside_domain and domains[key]["status"] != "inside":
            unavailable["constraint_outside_domain"] += 1
        elif constraints and constraints.allowed_elements and (
            row.element not in constraints.allowed_elements
        ):
            unavailable["constraint_element"] += 1
        elif constraints and constraints.allowed_species and (
            row.species not in constraints.allowed_species
        ):
            unavailable["constraint_species"] += 1
        elif constraints and constraints.allowed_material_classes and (
            row.material_class not in constraints.allowed_material_classes
        ):
            unavailable["constraint_material_class"] += 1
        elif outcomes is not None and outcomes["excluded"].get(key):
            unavailable.update(outcomes["excluded"][key])
        else:
            eligible[key] = (group, identity)
        if before is not None and key not in eligible:
            reasons = ",".join(sorted(unavailable - before))
            if key in requested:
                raise ValueError(f"manual_selection_ineligible:{key}:{reasons}")
            decisions[key].update(status="excluded", reason=reasons)
    for key, (group, _) in list(eligible.items()):
        if group in protected_groups:
            del eligible[key]
            unavailable["linked_to_seen_or_holdout_family"] += 1
            if key in decisions:
                decisions[key].update(status="excluded", reason="linked_to_seen_or_holdout_family",
                                      linked_sample_id=protected_groups[group])
        elif group in conflicting_groups:
            del eligible[key]
            unavailable["conflicting_group_category"] += 1
            if key in decisions:
                decisions[key].update(status="excluded", reason="conflicting_group_category")
    if manual:
        if len(manual) != len(set(manual)) or len(manual) > plan.count:
            raise ValueError("manual_selection_duplicate_or_over_count")
        for key in manual:
            if key not in by_id:
                raise ValueError("manual_selection_unknown:" + key)
            if key not in eligible:
                raise ValueError("manual_selection_linked_holdout_or_conflict:" + key)
        if sum(eligible[key][1]["cost"] for key in manual) > plan.budget:
            raise ValueError("manual_selection_over_budget")
        if len({eligible[key][0] for key in manual}) != len(manual):
            raise ValueError("manual_selection_linked_candidates")
        if outcomes is not None and len({tuple(by_vector[key]) for key in manual}) != len(manual):
            raise ValueError("manual_selection_repeated_joint_descriptors")
    pareto = plan.selection_mode == "pareto"
    bayesian = outcomes is None and plan.bayesian is not None
    batch_acquisition = outcomes.get("batch_acquisition") if outcomes is not None else None
    verification = None
    if pareto or bayesian:
        # A candidate that cannot fit the initial budget cannot define a feasible front.
        feasible = {
            key: entry for key, entry in eligible.items()
            if entry[1]["cost"] <= plan.budget
        }
        if len(feasible) != len(eligible):
            unavailable["over_initial_budget"] += len(eligible) - len(feasible)
            for key in (decisions.keys() & eligible.keys()) - feasible.keys():
                decisions[key].update(status="excluded", reason="over_initial_budget")
        eligible = feasible
    if outcomes is not None:
        objective_values = [outcomes["values"][key] for key in eligible]
        ranks = _pareto_ranks(list(eligible), objective_values)
        if plan.front_verification and objective_values:
            verification = _verify_front(
                plan.front_verification, objective_values,
                {i for i, key in enumerate(eligible) if ranks[key] == 0},
            )
    elif pareto:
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
    has_spread = all(by_id[key].get("tree_std") is not None for key in eligible)
    base = dict(
        parameters=plan.model_dump(exclude={"rows"}),
        artifact_sha256=request.expected_sha256,
        parent_request_sha256=artifact["request_sha256"],
        dataset_sha256=training_data["sha256"],
        pool_sha256=pool_digest,
        available=len(eligible), excluded=dict(unavailable), cost_unit=plan.cost_unit,
    )
    if prior_structures:
        base["electronic_review"] = dict(
            purpose_sha256=purposes, known_structures=review,
            **(dict(
                partial_targets=partial,
                partial_scope="Unconfirmed targets have unknown job status here. Match the observation to "
                              "prior plan.selected and check open_by_plan and target feedback. If still needed, "
                              "review only that target with predict_grouped_v1 and fresh per-target costs.",
            ) if partial else {}),
            same_pool_observations=len(observations) - len(set(observations.values())) if observations else None,
            scope="Same declared model target, reference, settings and electronic observations. "
                  "No inference of energy equivalence or actual payment.",
        )
    if manual:
        # Keep eligible-pool diagnostics but never fill, substitute or attribute
        # an algorithmic score to a caller's choices.
        for key in decisions.keys() & eligible.keys():
            if key in requested:
                decisions[key].update(status="selected", reason="manual_choice", step=manual.index(key) + 1)
            else:
                decisions[key].update(status="not_selected", reason="not_requested")
        choices = [dict(eligible[key][1], domain=domains[key]["status"]) for key in manual]
        reviewed = dict(
            **base, selected=choices, cost=sum(row["cost"] for row in choices),
            method=MANUAL if outcomes is None else JOINT_MANUAL, selection_mode="manual",
            selection_scope="Caller-selected eligible IDs in supplied order. No optimization or submission.",
        )
        if outcomes is None:
            reviewed["selected_predictions"] = {key: by_id[key] for key in manual}
            reviewed["uncertainty_basis"] = "Tree spread is a heuristic." if has_spread else "unavailable"
        if pareto:
            reviewed["pareto_front_ids"] = sorted(key for key, rank in ranks.items() if rank == 0)
            if plan.front_verification:
                reviewed["front_verification"] = verification
        return reviewed | {"plan_sha256": digest(reviewed)}

    indices = {key: index for index, key in enumerate(eligible)}
    normalized = (np.asarray([by_vector[key] for key in eligible]) - center) / scale if eligible else None

    # Rank by tree disagreement, then favor descriptor distance from the chosen batch.
    if outcomes is None and not pareto and not bayesian and not has_spread:
        raise ValueError("acquisition_requires_ensemble_uncertainty")
    spreads = {key: by_id[key].get("tree_std") or 0.0 for key in eligible}
    # Greedy mode retains unaffordable rows for availability reporting.
    # They must not rescale uncertainty relative to diversity in the batch.
    maximum = max(
        (spread for key, spread in spreads.items() if eligible[key][1]["cost"] <= plan.budget),
        default=0,
    ) or 1
    bayes_report = None
    gaps = {}
    if outcomes is not None:
        gaps = outcomes.get("disagreement", {})
        max_gap = max((gaps.get(key, 0.0) for key in eligible), default=0.0) or 1.0
        priorities = {key: gaps.get(key, 0.0) / max_gap for key in eligible}
    elif bayesian:
        priorities, bayes_report = _bayesian_scores(
            artifact, plan.bayesian, list(eligible), by_vector,
            {key: identity["cost"] for key, (_, identity) in eligible.items()},
        )
    else:
        priorities = {key: value / maximum for key, value in spreads.items()}
    selected = []
    remaining = plan.budget
    selected_groups = set()
    novelty = np.zeros(len(indices))
    chosen_descriptors = set()
    descriptor_keys = {key: tuple(by_vector[key]) for key in eligible} if outcomes is not None else {}
    batch_scores, batch_report = batch_acquisition() if batch_acquisition else (None, None)

    def score(key: str) -> float:
        distance = float(novelty[indices[key]])
        value: float = (1 - plan.diversity_weight) * priorities[key] + (
            plan.diversity_weight * distance / (1 + distance)
        )
        return value

    # Follow the same live pool and ordering as the greedy pass, not the
    # later random baseline or a second fit with altered manual choices.
    watching = decisions.keys() & eligible.keys()
    for item in tuple(watching):
        if eligible[item][1]["cost"] > remaining:
            decisions[item].update(status="not_selected", reason="over_initial_budget")
            watching.remove(item)
    while len(selected) < plan.count:
        pool = [
            key
            for key, (group, row) in eligible.items()
            if group not in selected_groups and row["cost"] <= remaining and (
                key not in descriptor_keys or descriptor_keys[key] not in chosen_descriptors
            )
        ]
        if not pool:
            break
        if batch_scores:
            log_improvements = batch_scores(pool, [row["sample_id"] for row in selected])
            log_efficiency = {
                key: value - np.log(eligible[key][1]["cost"]) for key, value in log_improvements.items()
            }
            maximum = max(log_efficiency.values())
            priorities = {key: float(np.exp(value - maximum)) for key, value in log_efficiency.items()}
        key = min(pool, key=lambda item: (
            0 if batch_scores else ranks[item], -score(item), eligible[item][1]["cost"], item,
        ))
        group, identity = eligible[key]
        selected.append(dict(
            identity, acquisition_score=score(key), domain=domains[key]["status"],
            **({"pareto_rank": ranks[key]} if pareto else {}),
        ))
        for item in tuple(watching):
            decision = decisions[item]
            item_group, candidate = eligible[item]
            distance = float(novelty[indices[item]])
            decision.update(
                step=len(selected), budget_before=remaining, chosen_sample_id=key,
                chosen_score=selected[-1]["acquisition_score"], chosen_cost=identity["cost"],
                score=score(item), priority=priorities[item], diversity_weight=plan.diversity_weight,
                diversity=distance / (1 + distance),
                priority_basis="normalized_ei_per_cost" if bayesian else (
                    "normalized_tree_spread" if has_spread else "no_spread"
                ),
            )
            if not bayesian and has_spread:
                decision.update(tree_std=spreads[item], spread_normalizer=maximum)
            if pareto:
                decision.update(pareto_rank=ranks[item], chosen_pareto_rank=ranks[key])
            if item == key:
                decision.update(status="selected", reason=plan.selection_mode)
            elif len(selected) == plan.count:
                decision.update(status="not_selected", reason="count_reached")
            elif group == item_group:
                decision.update(status="not_selected", reason="linked_to_selected")
            elif candidate["cost"] > remaining - identity["cost"]:
                decision.update(status="not_selected", reason="remaining_budget")
            else:
                continue
            watching.remove(item)
        if key in gaps:
            selected[-1]["model_disagreement"] = gaps[key]
        if batch_scores:
            selected[-1].update(
                log_expected_hypervolume_improvement=log_improvements[key],
                log_expected_hypervolume_improvement_per_cost=float(log_efficiency[key]),
                pending_selected_count=len(selected) - 1,
            )
        selected_groups.add(group)
        if outcomes is not None:
            chosen_descriptors.add(descriptor_keys[key])
        remaining -= identity["cost"]
        if plan.diversity_weight and len(selected) < plan.count:
            distances = np.linalg.norm(normalized - normalized[indices[key]], axis=1)
            novelty = distances if len(selected) == 1 else np.minimum(novelty, distances)
    random_remaining = plan.budget
    random_groups = set()
    random_selected = []
    random_descriptors = set()
    random_seed = digest(sorted(bound_pool, key=lambda row: row["sample_id"]))
    for key in sorted(eligible, key=lambda item: digest([random_seed, item])):
        group, identity = eligible[key]
        if group in random_groups or identity["cost"] > random_remaining or (
            key in descriptor_keys and descriptor_keys[key] in random_descriptors
        ):
            continue
        random_selected.append(key)
        random_groups.add(group)
        if key in descriptor_keys:
            random_descriptors.add(descriptor_keys[key])
        random_remaining -= identity["cost"]
        if len(random_selected) == plan.count:
            break
    result = dict(
        method=(
            "pareto_tree_disagreement_and_diversity_v1" if has_spread
            else "pareto_prediction_cost_and_diversity_v1"
        ) if pareto else "tree_disagreement_and_greedy_feature_diversity_v1",
        **base,
        selected=selected,
        cost=plan.budget - remaining,
        random_baseline=dict(
            selected=random_selected,
            count=len(random_selected),
            cost=plan.budget - random_remaining,
            scope="Deterministic hash-order feasible sample with the same group and cost constraints.",
        ),
        uncertainty_basis=(
            "Tree prediction spread is a heuristic." if has_spread else "unavailable"
        ),
        selection_scope=(
            "Deterministic Pareto-front budget selection. Inclusion probabilities are unavailable."
            if pareto
            else "Deterministic budget selection. Inclusion probabilities are unavailable."
        ),
    )
    if outcomes is not None:
        result.update(
            method="multiobjective_pareto_v1",
            selection_mode="pareto",
            pareto_front_ids=sorted(key for key, rank in ranks.items() if rank == 0),
            front_verification=verification,
            excluded_candidate_count=len(plan.rows) - len(eligible),
            repeated_descriptor_candidates=len(eligible) - len(set(descriptor_keys.values())),
            uncertainty_basis="Per-target marginal intervals when supported.",
        )
    elif pareto:
        result.update(selection_mode=plan.selection_mode, objectives=plan.objectives,
                      pareto_front_ids=sorted(key for key, rank in ranks.items() if rank == 0))
        if plan.front_verification:
            result["front_verification"] = verification
    if batch_report:
        result.update(
            method="multiobjective_botorch_qlognehvi_v1", selection_mode="bayesian", bayesian=batch_report,
            selection_scope="Greedy incremental hypervolume improvement per declared cost with batch diversity.",
        )
    if bayesian:
        scores = bayes_report.pop("log_expected_improvement", {})
        for row in selected:
            row["log_expected_improvement"] = scores[row["sample_id"]]
        result.update(
            method="botorch_log_ei_cost_and_diversity_v1", selection_mode="bayesian",
            bayesian=bayes_report, uncertainty_basis="Exploratory fixed GP posterior.",
            selection_scope="Deterministic budget selection with a fixed posterior across the batch.",
        )
    return result | {"plan_sha256": digest(result)}


class FeedbackOutcome(_Record):
    sample_id: ExactIdentifier
    status: Literal["completed", "failed", "running", "pending", "disputed"]
    reason: str | None = None


class AcquisitionFeedback(_Record):
    next_round: NextRound | None = Field(default=None, exclude_if=lambda value: value is None)
    plan: dict
    expected_plan_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    expected_artifact_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    outcomes: list[FeedbackOutcome] = Field(default_factory=list)
    new_batches: int = Field(default=1, ge=0)
    previous: AcquisitionFeedback | None = None


def feedback_choices(
    feedback: AcquisitionFeedback | MultiobjectiveFeedback, target: str | None = None,
) -> tuple[JsonDict, dict[str, str]]:
    """Match late terminal outcomes only through the intact continuation chain."""
    def outcomes(item: AcquisitionFeedback | MultiobjectiveFeedback) -> list[FeedbackOutcome]:
        rows = item.outcomes
        if isinstance(rows, dict):
            if target is None:
                raise ValueError("missing_feedback_target")
            return rows.get(target, [])
        return rows

    selected = {verified_identifier(r["sample_id"]): r for r in feedback.plan["selected"]}
    if len(selected) != len(feedback.plan["selected"]):
        raise ValueError("acquisition_feedback_duplicate_selection")
    late: dict[str, str] = {}
    missing = {
        r.sample_id for r in outcomes(feedback) if r.status in ("completed", "failed", "disputed")
    } - selected.keys()
    current = feedback
    while missing and current.previous:
        params = current.plan.get("parameters")
        if not isinstance(params, dict) or not params.get("continuation"):
            break
        current = current.previous
        reports = {r.sample_id: r.status for r in outcomes(current)}
        for choice in current.plan["selected"]:
            key = choice["sample_id"]
            if key not in missing:
                continue
            # An absent report can be an open attempt or a direct label;
            # bind_feedback checks the verified parent rows before accepting it.
            if reports.get(key) in (None, "running", "pending"):
                selected[key] = choice
                late[key] = current.expected_plan_sha256
            # Never skip a newer attempt to match an older one.
            missing.remove(key)
        # Never reopen an attempt resolved in an intervening round.
        missing.difference_update(reports)
    return selected, late


def late_prediction_times(
    feedback: AcquisitionFeedback | MultiobjectiveFeedback, late: dict[str, str],
) -> dict[str, str | None]:
    """Use the originating attempt, not the later reconciliation round."""
    if not late:
        return {}
    clocks = {}
    previous = feedback.previous
    while previous:
        clocks[previous.expected_plan_sha256] = previous.plan["parameters"].get("predicted_at")
        previous = previous.previous
    return {key: clocks[pin] for key, pin in late.items()}


class _AcquisitionCharges(Acquisition):
    # Replaying a nonempty pool can yield no *new* charges.
    rows: list[AcquisitionRow]


def _check_feedback_budget(
    plan: dict[str, object], selection_type: type[Acquisition] | type[MultiobjectiveSelection] = _AcquisitionCharges,
    *, previous: AcquisitionFeedback | MultiobjectiveFeedback | None = None,
) -> None:
    """Verify the selected charges against the plan, even on outcome-only replays."""
    parameters = plan.get("parameters")
    selected = plan.get("selected")
    error = "acquisition_feedback_budget_mismatch"
    if (
        not isinstance(parameters, dict) or "rows" in parameters or not isinstance(selected, list)
        or not all(isinstance(row, dict) for row in selected)
    ):
        raise ValueError(error)
    if any(
        _missing_identity(row)
        or any(
            not isinstance(row.get(k), str) or not re.fullmatch("[a-fA-F0-9]{64}", row[k])
            for k in ("source_sha256", "values_sha256")
        )
        for row in selected
    ):
        raise ValueError("acquisition_feedback_missing_identity")
    # Reuse the strict input contract for costs, constraints and units. The
    # full pool is not present, so this cannot verify optimality or provenance.
    rows = [{key: row[key] for key in AcquisitionRow.model_fields if key in row} for row in selected]
    try:
        selection = selection_type.model_validate({**parameters, "rows": rows})
    except ValueError as exc:
        raise ValueError(error) from exc
    method = MANUAL if isinstance(selection, Acquisition) else JOINT_MANUAL
    if (
        bool(selection.manual_sample_ids) != (plan.get("method") == method)
        or (selection.manual_sample_ids and selection.manual_sample_ids != [row.sample_id for row in selection.rows])
    ):
        raise ValueError("manual_selection_feedback_mismatch")
    if not rows and not selection.continuation:
        raise ValueError(error)
    if selection.continuation:
        model, pool = plan.get("artifact_sha256"), plan.get("pool_sha256")
        if not isinstance(model, str) or not isinstance(pool, str):
            raise ValueError(error)
        selection.continuation.check(selection.model_dump(exclude={"rows", "continuation"}), model, pool)
        check_history(selection.continuation, previous, pool)
    cap = selection.constraints.max_cost if selection.constraints else None
    total = sum(row.cost for row in selection.rows)
    if method == JOINT_MANUAL and (
        type(plan.get("selection_shortfall")) is not int
        or plan["selection_shortfall"] != (len(selection.manual_sample_ids) or selection.count) - len(selected)
    ):
        raise ValueError(error)
    if (
        len(selected) > selection.count or total > selection.budget
        or not set(selection.exclude_candidates).isdisjoint(row.sample_id for row in selection.rows)
        or type(plan.get("cost")) is not int or total != plan["cost"]
        or selection.cost_unit != plan.get("cost_unit")
        or (cap is not None and any(row.cost > cap for row in selection.rows))
    ):
        raise ValueError(error)
    if (
        len({row.sample_id for row in selection.rows}) != len(selected)
        or len(set(components(
            selection.rows, missing_group_ids=MISSING_GROUP_LABELS,
            structure_links={
                r["sample_id"]: r["electronic_observation_sha256"] for r in selected
                if "electronic_observation_sha256" in r
            } if all(plan.get("electronic_review", {}).get("purpose_sha256", [None])) else None,
        ))) != len(selected)
    ):
        raise ValueError("acquisition_feedback_duplicate_selection")


def _point_error(point, model, key, label):
    prediction = point["prediction"]
    if point["sample_id"] != key or type(prediction) not in (int, float) or not isfinite(prediction - label):
        raise ValueError("invalid_selected_prediction:" + key)
    evidence = point.get("interval_evidence")
    if not evidence:
        evidence = {"status": "diagnostic_only" if "lower" in point and "upper" in point else "unavailable"}
    return dict(
        artifact_sha256=model, prediction=prediction, error=prediction - label, interval_evidence=evidence,
        absolute_error=abs(prediction - label),
        **{k: point[k] for k in ("tree_std", "lower", "upper") if k in point},
    )


def forecast_review(feedback, verified, column, rows, *, joint):
    """Use only frozen plan forecasts and observations already bound to that attempt."""
    current = feedback.expected_plan_sha256
    target, unit = column["name"], column["unit"]
    plans = {}
    while feedback:
        plans[feedback.expected_plan_sha256] = feedback.plan
        feedback = feedback.previous
    observations = {row["sample_id"]: row for row in rows}
    report = []
    unavailable = {}
    for key in verified["appended"]:
        origin = verified.get("late_from_plan", {}).get(key, current)
        plan = plans[origin]
        retained = plan.get("selected_predictions", {}).get(key, {})
        primary = retained.get(target) if joint else retained
        version = plan["targets"][target] if joint else plan
        if not primary:
            unavailable[key] = "original_prediction_not_retained"
            continue  # Never score with a refit.
        source = observations[key]
        label = source["label"]
        item = dict(
            sample_id=key, task_id=source["task_id"], source_sha256=source["source_sha256"],
            plan_sha256=origin, predicted_at=plan["parameters"].get("predicted_at"),
            reference_available_at=source.get("reference_available_at"), observed=label,
            primary=_point_error(primary, version["artifact_sha256"], key, label),
        )
        comparison = plan.get("disagreement", {}) if joint else {}
        if comparison.get("target") == target and "selected_predictions" in comparison:
            other = _point_error(comparison["selected_predictions"][key], comparison["alternative_sha256"], key, label)
            gap = abs(primary["prediction"] - other["prediction"])
            if not isfinite(gap) or comparison["unit"] != plan["units"][target]:
                raise ValueError("invalid_selected_disagreement:" + key)
            item.update(alternative=other, model_disagreement=gap)
        elif comparison.get("target") == target:
            unavailable[key] = "alternative_prediction_not_retained"
        report.append(item)
    return dict(
        target=target, unit=unit, rows=report, unavailable=unavailable,
        scope="Prediction minus appended label on a selected batch. Neither tree spread nor a model gap is confidence "
              "or performance. No independent test, calibration or chronology inferred from a plan digest.",
    )


def bind_feedback(previous, incoming, provenance, raw, *, joint_projection=False):
    from chem_compute_ml.matrix_regression import digest

    feedback = AcquisitionFeedback.model_validate(raw)
    plan = {k: v for k, v in feedback.plan.items() if k != "plan_sha256"}
    if (
        plan.get("method") not in (
            "tree_disagreement_and_greedy_feature_diversity_v1",
            "pareto_tree_disagreement_and_diversity_v1",
            "pareto_prediction_cost_and_diversity_v1",
            "botorch_log_ei_cost_and_diversity_v1",
            MANUAL, *MULTIOBJECTIVE_METHODS,
        )
        or digest(plan) != feedback.expected_plan_sha256
        or feedback.plan.get("plan_sha256") != feedback.expected_plan_sha256
    ):
        raise ValueError("acquisition_plan_digest_mismatch")
    # Only projections made in-process from a validated joint plan omit charges.
    if joint_projection:
        if (
            plan.get("method") not in MULTIOBJECTIVE_METHODS
            or not isinstance(plan.get("parameters"), dict)
            or set(plan["parameters"]) != {"predicted_at"}
            or "cost" in plan or "cost_unit" in plan
        ):
            raise ValueError("multiobjective_feedback_plan_mismatch")
    else:
        if plan.get("method") in MULTIOBJECTIVE_METHODS:
            raise ValueError("acquisition_feedback_budget_mismatch")
        _check_feedback_budget(plan, previous=feedback.previous)
    model = GroupedRegression.model_validate(previous)
    if digest(model.model_dump()) != plan.get("parent_request_sha256"):
        raise ValueError("acquisition_parent_request_mismatch")
    if _dataset_version(model)["sha256"] != plan.get("dataset_sha256"):
        raise ValueError("acquisition_parent_dataset_mismatch")
    artifact = plan.get("artifact_sha256")
    if (
        not isinstance(artifact, str) or not re.fullmatch("[a-f0-9]{64}", artifact)
        or (feedback.expected_artifact_sha256 is not None and feedback.expected_artifact_sha256 != artifact)
    ):
        raise ValueError("acquisition_artifact_version_mismatch")
    selected, late = feedback_choices(feedback)
    if joint_projection:
        # Derived only from the validated joint plan, never user-supplied charges.
        late = plan.get("late_from_plan", {})
    if late:
        for prior in model.rows:
            if prior.sample_id in late:
                raise ValueError("acquisition_feedback_already_labelled:" + prior.sample_id)
    ids = [r["sample_id"] for r in incoming]
    if len(ids) != len(set(ids)) or not set(ids) <= selected.keys():
        raise ValueError("acquisition_feedback_sample_mismatch")
    outcomes = {row.sample_id: row for row in feedback.outcomes}
    if not ids and not outcomes and not (joint_projection and not selected):
        raise ValueError("acquisition_feedback_requires_labels_or_outcomes")
    if len(outcomes) != len(feedback.outcomes) or not outcomes.keys() <= selected.keys():
        raise ValueError("acquisition_feedback_outcome_identity_mismatch")
    for key, outcome in outcomes.items():
        if (outcome.status == "completed") != (key in ids):
            raise ValueError("acquisition_feedback_label_status_mismatch:" + key)
    late_times = (
        plan.get("late_prediction_times", {}) if joint_projection
        else late_prediction_times(feedback, late)
    )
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
                or row.get("structure_sha256") != choice.get("structure_sha256")
                or row.get("electronic_observation_sha256") != choice.get("electronic_observation_sha256")
                or row["split"] != ("train" if model.coverage else None)
            )
        ):
            raise ValueError("acquisition_feedback_source_or_split_mismatch:" + key)
        predicted_at = late_times[key] if key in late else plan["parameters"].get("predicted_at")
        if predicted_at is not None and (
            row.get("reference_available_at") is None
            or timestamp(row["reference_available_at"]) <= timestamp(predicted_at)
        ):
            raise ValueError("acquisition_feedback_reference_predates_prediction:" + key)
    failed = {key: row.reason for key, row in outcomes.items() if row.status == "failed"}
    disputed = {key: row.reason for key, row in outcomes.items() if row.status == "disputed"}
    report = dict(
        plan_sha256=feedback.expected_plan_sha256,
        previous_artifact_sha256=plan["artifact_sha256"],
        appended=ids,
        previous_dataset_sha256=plan["dataset_sha256"],
        pending=sorted(selected.keys() - set(ids) - failed.keys() - disputed.keys()),
        failed=failed,
        **({"disputed": disputed} if disputed else {}),
        running=sorted(key for key, row in outcomes.items() if row.status == "running"),
        statuses={
            key: outcome.status for key, outcome in sorted(outcomes.items())
        },
        completed=sorted(ids),
        **({"late_from_plan": late} if late else {}),
        holdout_reused=bool(model.coverage),
    )
    if ids and not joint_projection and (late or "selected_predictions" in plan):
        audit = forecast_review(feedback, report, model.target.model_dump(), incoming, joint=False)
        if audit["rows"]:
            report["forecast_review"] = audit
    return report
