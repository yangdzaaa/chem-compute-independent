"""Split conformal intervals based on one maximum residual per independent group."""

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from math import ceil, isfinite
from statistics import mean
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from chem_compute_ml.candidate_eligibility import ExactIdentifier


class DeltaRow(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        str_strip_whitespace=True,
        str_min_length=1,
    )
    sample_id: ExactIdentifier
    model_ref: ExactIdentifier
    element: str
    species: str
    predicted_delta_ev: float
    dft_delta_ev: float | None = None
    split: Literal["train", "calibration", "test", "historical"]
    material_id: ExactIdentifier | None = None
    parent_id: ExactIdentifier | None = None
    rotation_group: ExactIdentifier | None = None
    settings_hash: str | None = None
    domain_ref: str | None = None
    facet: str | None = None
    source_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    weights_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    coverage: float = Field(gt=0, lt=1)
    rows: list[DeltaRow] = Field(min_length=1)
    holdout_by: list[Literal["element", "facet", "species"]] = Field(default_factory=list)


class _SplitRow(Protocol):
    @property
    def split(self) -> str | None: ...


def components(
    rows: Sequence[_SplitRow], *, missing_group_ids: frozenset[str] = frozenset(),
    structure_links: dict[str, str] | None = None,
) -> list[int]:
    from scipy.cluster.hierarchy import DisjointSet

    groups = DisjointSet(range(len(rows)))
    first: dict[tuple[str, str], int] = {}
    for i, row in enumerate(rows):
        for field in (
            "material_id", "parent_id", "rotation_group", "sample_id", "source_sha256",
            "dft_observation_key", "structure_sha256",
        ):
            value = getattr(row, field, None)
            if field == "structure_sha256" and structure_links:
                value = structure_links.get(getattr(row, "sample_id", ""), value)
            if value is not None:
                if (
                    missing_group_ids
                    and field in {"material_id", "parent_id", "rotation_group"}
                    and value.lower() in missing_group_ids
                ):
                    continue
                if field == "source_sha256":
                    value = value.lower()
                groups.merge(i, first.setdefault((field, value), i))
    ids = [groups[i] for i in range(len(rows))]
    splits: dict[int, str | None] = {}
    for group, row in zip(ids, rows, strict=True):
        if splits.setdefault(group, row.split) != row.split:
            raise ValueError("material_parent_or_rotation_leakage")
    return ids


def intervals(records, coverage):
    """Records use caller target units. No test label participates in quantile selection."""
    scores = defaultdict(float)
    seen = set()
    tests = []
    for row in records:
        if row["split"] == "test":
            tests.append(row)
            continue
        seen.add(row["element"])
        if row["split"] == "calibration":
            group = row["group"]
            scores[group] = max(scores[group], abs(row["prediction"] - row["label"]))
    index = ceil((len(scores) + 1) * Fraction(str(coverage)))
    if index > len(scores):
        return dict(status="insufficient_calibration_groups", calibration_groups=len(scores))
    radius = sorted(scores.values())[index - 1]
    if not isfinite(2 * radius):
        raise ValueError("nonfinite_interval")
    bins = defaultdict(list)
    for row in tests:
        row.update(
            lower=row["prediction"] - radius,
            upper=row["prediction"] + radius,
            covered=abs(row["label"] - row["prediction"]) <= radius,
        )
        bins[row["element"], row["species"]].append(row)
    strata = [
        dict(
            element=e,
            species=s,
            count=len(group),
            independent_groups=len({r["group"] for r in group}),
            coverage=mean(r["covered"] for r in group),
            group_coverage=_group_coverage(group),
            mean_width=2 * radius,
            unseen_element=e not in seen,
        )
        for (e, s), group in sorted(bins.items())
    ]
    return dict(
        status="empirical",
        nominal=coverage,
        calibration_groups=len(scores),
        radius=radius,
        tested=len(tests),
        strata=strata,
        tests=tests,
        coverage=mean(r["covered"] for r in tests),
        test_groups=len({r["group"] for r in tests}),
        group_coverage=_group_coverage(tests),
        group_coverage_interval=_coverage_interval(tests),
        mean_width=2 * radius,
        limitation="Unseen means absent from supplied train and calibration rows. Distribution shift can invalidate nominal coverage.",
    )


def _group_outcomes(rows):
    outcomes = defaultdict(lambda: True)
    for row in rows:
        outcomes[row["group"]] &= row["covered"]
    return list(outcomes.values())


def _group_coverage(rows):
    return mean(_group_outcomes(rows))


def _coverage_interval(rows):
    from scipy.stats import binomtest

    outcomes = _group_outcomes(rows)
    interval = binomtest(sum(outcomes), len(outcomes)).proportion_ci(confidence_level=0.95)
    return dict(
        covered=sum(outcomes),
        groups=len(outcomes),
        lower=interval.low,
        upper=interval.high,
        confidence=0.95,
        scope="Exact binomial interval for independent test groups under a common coverage probability.",
    )


def calibrate(raw):
    plan = Calibration.model_validate(raw)
    if len(set(plan.holdout_by)) != len(plan.holdout_by):
        raise ValueError("duplicate_calibration_holdout_dimension")
    groups = components(plan.rows)
    holdout_groups = {}
    for row in plan.rows:
        if not plan.holdout_by or row.split == "historical":
            continue
        key = tuple(getattr(row, field) for field in plan.holdout_by)
        if None in key:
            raise ValueError("calibration_holdout_identity_missing")
        held = row.split == "test"
        if holdout_groups.setdefault(key, held) != held:
            raise ValueError("calibration_holdout_category_leakage")
    by_model = defaultdict(list)
    for group, row in zip(groups, plan.rows, strict=True):
        by_model[row.model_ref].append((group, row))
    reports = []
    for model, items in sorted(by_model.items()):
        rows = [row for _, row in items]
        if len({r.sample_id for r in rows}) != len(rows):
            raise ValueError("duplicate_model_sample")
        limits = []
        if {r.split for r in rows} != {"train", "calibration", "test"}:
            limits.append("independent_splits_missing")
        if any(not (r.material_id and r.parent_id and r.rotation_group) for r in rows):
            limits.append("family_identity_missing")
        if any(not r.domain_ref for r in rows):
            limits.append("applicability_unverified")
        settings = {r.settings_hash for r in rows}
        if len(settings) != 1 or None in settings:
            limits.append("mixed_or_missing_settings")
        if any(r.dft_delta_ev is None for r in rows if r.split != "train"):
            limits.append("missing_reference")
        weights = {r.weights_sha256 for r in rows}
        if len(weights) != 1:
            limits.append("weight_fingerprint_missing_or_changed")
        report = dict(model_ref=model, status="not_evaluated", limitations=limits)
        history = [
            abs(r.predicted_delta_ev - r.dft_delta_ev)
            for r in rows
            if r.split == "historical" and r.dft_delta_ev is not None
        ]
        if history and len(settings) == 1:
            report.update(historical_count=len(history), descriptive_mae_ev=mean(history))
        if not limits:
            report.update(
                intervals(
                    [
                        dict(
                            group=g,
                            split=r.split,
                            sample_id=r.sample_id,
                            element=r.element,
                            species=r.species,
                            facet=r.facet,
                            label=r.dft_delta_ev,
                            prediction=r.predicted_delta_ev,
                        )
                        for g, r in items
                    ],
                    plan.coverage,
                )
            )
            if report["status"] == "empirical":
                bins = defaultdict(list)
                for test in report["tests"]:
                    bins[test["element"], test["facet"], test["species"]].append(test)
                report["facet_strata"] = [
                    dict(element=element, facet=facet, species=species, **_coverage_interval(tests))
                    for (element, facet, species), tests in sorted(
                        bins.items(), key=lambda entry: repr(entry[0])
                    )
                ]
        reports.append(report)
    return dict(
        models=reports,
        unit="eV",
        target="within-method energy change",
        independence_verified=False,
        holdout_by=plan.holdout_by,
    )
