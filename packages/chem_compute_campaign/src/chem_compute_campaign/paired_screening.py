"""A=direct DFT, B=height search, C=MLIP relax. No execution side effects."""

from collections import defaultdict
from math import isfinite
from random import Random
from statistics import mean

from .result_cost import _outcomes, _stats, observed_attempt

MATCH = (
    "initial_hash",
    "parent_id",
    "metal",
    "facet",
    "adsorbate",
    "dft_settings_hash",
    "acceptance_rule",
    "environment",
)
METRICS = (
    "first_force",
    "scf_iterations",
    "ionic_steps",
    "dft_core_hours",
    "wall_s",
    "human_interventions",
    "accepted",
    "identity_retained",
    "top_k_recall",
    "false_elimination_rate",
)


def _paired_delta(pairs, field):
    from scipy.stats import t

    groups = defaultdict(list)
    for a, b in pairs:
        x, y = a.get(field), b.get(field)
        if x is None or y is None:
            continue
        if field in ("accepted", "identity_retained") and (
            type(x) is not bool or type(y) is not bool
        ):
            raise ValueError("expected_boolean_outcome")
        if not isfinite(x) or not isfinite(y):
            raise ValueError("nonfinite_pair")
        groups[a["parent_id"]].append(float(y) - float(x))
    values = [mean(v) for v in groups.values()]
    interval = None
    if len(values) > 1:
        from statistics import stdev

        width = float(t.ppf(0.975, len(values) - 1)) * stdev(values) / len(values) ** 0.5
        interval = [mean(values) - width, mean(values) + width]
    return {
        "parents": len(values),
        "pairs": sum(map(len, groups.values())),
        "delta": mean(values) if values else None,
        "parent_mean_t95": interval,
    }


def _arm_summary(rows):
    accepted = _outcomes([r.get("accepted") for r in rows], True)
    identity = _outcomes([r.get("identity_retained") for r in rows], True)
    costs = _stats(rows, "dft_core_hours")
    results = [r.get("result_id") for r in rows if r.get("accepted") is True]
    unique = len(set(results)) if all(results) else None
    return {
        "acceptance": accepted,
        "identity_retained": identity,
        "unique_valid": unique,
        "dft_core_hours": costs,
        "dft_core_hours_per_unique_valid": costs["sum"] / unique
        if unique and not accepted["pending"] and not costs["unknown"]
        else None,
    }


def evaluate_pairs(plan):
    if any(not 0 <= v <= 1 for v in plan.get("limits", {}).values()):
        raise ValueError("invalid_reliability_limits")
    held = set(plan["holdout_metals"])
    splits = {}
    selected = {}
    strata = defaultdict(list)
    for row in plan["origins"]:
        if not all(row.get(k) for k in (*MATCH, "pair_id")):
            raise ValueError("incomplete_matching_fields")
        split = "test" if row["metal"] in held else "development"
        for group in (("parent", row["parent_id"]), ("geometry", row["initial_hash"])):
            if splits.setdefault(group, split) != split:
                raise ValueError("parent_or_geometry_leakage")
        if row["pair_id"] in selected:
            raise ValueError("duplicate_pair_id")
        selected[row["pair_id"]] = {**row, "split": split}
        strata[(row["metal"], row["facet"], row["adsorbate"])].append(row["pair_id"])
    if "per_stratum" in plan:
        budget = plan["per_stratum"]
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid_stratum_budget")
        rng = Random(plan["seed"])
        ids = [
            i
            for k in sorted(strata)
            for i in rng.sample(sorted(strata[k]), min(budget, len(strata[k])))
        ]
        selected = {i: selected[i] for i in ids}
    runs = {}
    for run in plan.get("runs", []):
        run = observed_attempt(run)
        pid, arm = run["pair_id"], run["arm"]
        if arm not in ("A", "B", "C") or pid not in selected or (pid, arm) in runs:
            raise ValueError("unknown_or_duplicate_pair_arm")
        origin = selected[pid]
        if any(run.get(k) != origin[k] for k in MATCH):
            raise ValueError("unmatched_pair")
        if (
            str(run.get("state", "")).lower()
            in {
                "pending",
                "running",
                "unknown",
                "queued",
                "uncollected",
                "submitted",
                "parsed",
                "awaiting_review",
                "configuring",
            }
            and run.get("accepted") is not None
        ):
            raise ValueError("unresolved_pair_outcome")
        if run.get("accepted") is True and str(run.get("state", "")).upper() in {
            "FAILED",
            "CANCELLED",
            "CANCELED",
            "TIMEOUT",
            "OUT_OF_MEMORY",
        }:
            raise ValueError("failed_pair_outcome")
        for field in ("accepted", "identity_retained"):
            if run.get(field) is not None and type(run[field]) is not bool:
                raise ValueError("expected_boolean_outcome")
        for field in ("top_k_recall", "false_elimination_rate"):
            if run.get(field) is not None and not 0 <= run[field] <= 1:
                raise ValueError("invalid_screening_fraction")
        runs[pid, arm] = run
    groups = defaultdict(list)
    for pid, r in selected.items():
        groups[r["split"], r["metal"], r["facet"], r["adsorbate"]].append(pid)
        groups[r["split"], None, None, None].append(pid)
    comparisons = []
    for (split, metal, facet, ads), ids in groups.items():
        summaries = {arm: _arm_summary([runs.get((i, arm), {}) for i in ids]) for arm in "ABC"}
        for arm in ("B", "C"):
            pairs = [
                (runs[i, "A"], runs[i, arm]) for i in ids if (i, "A") in runs and (i, arm) in runs
            ]
            metrics = {k: _paired_delta(pairs, k) for k in METRICS}
            limits = plan.get("limits", {})
            decision = "insufficient_evidence"
            direct_cost = summaries["A"]["dft_core_hours_per_unique_valid"]
            arm_cost = summaries[arm]["dft_core_hours_per_unique_valid"]
            if (
                split == "test"
                and all(
                    k in limits
                    for k in (
                        "min_recall",
                        "max_false_elimination",
                        "max_acceptance_loss",
                        "max_identity_loss",
                    )
                )
                and len(pairs) == len(ids)
                # Spending less on two entirely unsuccessful arms proves no gain.
                and any(a.get("accepted") is True for a, _ in pairs)
                and any(b.get("accepted") is True for _, b in pairs)
                and all(
                    metrics[k]["pairs"] == len(ids) and metrics[k]["parent_mean_t95"] is not None
                    for k in (
                        "accepted",
                        "identity_retained",
                        "dft_core_hours",
                        "top_k_recall",
                        "false_elimination_rate",
                    )
                )
            ):
                safe = all(
                    b["top_k_recall"] >= max(a["top_k_recall"], limits["min_recall"])
                    and b["false_elimination_rate"]
                    <= min(a["false_elimination_rate"], limits["max_false_elimination"])
                    for a, b in pairs
                )
                safe &= metrics["accepted"]["parent_mean_t95"][0] >= -limits["max_acceptance_loss"]
                safe &= (
                    metrics["identity_retained"]["parent_mean_t95"][0]
                    >= -limits["max_identity_loss"]
                )
                if not safe or (
                    arm_cost is not None and direct_cost is not None and arm_cost >= direct_cost
                ):
                    decision = "retain_direct_control"
                elif (
                    arm_cost is not None
                    and direct_cost is not None
                    and metrics["dft_core_hours"]["parent_mean_t95"][1] < 0
                ):
                    decision = (
                        "prioritize_height_test"
                        if arm == "B"
                        else "prioritize_preoptimization_test"
                    )
            comparisons.append(
                dict(
                    split=split,
                    metal=metal,
                    facet=facet,
                    adsorbate=ads,
                    arm=arm,
                    expected=len(ids),
                    arm_summary={key: summaries[key] for key in ("A", arm)},
                    metrics=metrics,
                    decision=decision,
                )
            )
    return {
        "version": "paired-dft.v1",
        "arms": {"A": "direct", "B": "height", "C": "preoptimization"},
        "design": list(selected.values()),
        "comparisons": comparisons,
        "runs": list(runs.values()),
        "missing": [[i, k] for i in selected for k in "ABC" if (i, k) not in runs],
        "interval_assumption": "independent parent means, Student t, descriptive for small groups",
        "execution_performed": False,
    }
