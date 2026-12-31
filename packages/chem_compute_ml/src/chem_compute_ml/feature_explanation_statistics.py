"""Group-preserving perturbations and summaries for regression explanations."""

from collections import Counter, defaultdict
from dataclasses import dataclass


def correlation_sets(values, threshold):
    """Return connected components of the training-only absolute Pearson graph."""
    import numpy as np
    from scipy.cluster.hierarchy import DisjointSet

    spread = np.max(np.abs(values), axis=0)
    scaled = values / np.where(spread == 0, 1, spread)
    centered = scaled - scaled.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    normalized = centered / np.where(norms == 0, 1, norms)
    correlations = np.clip(np.abs(normalized.T @ normalized), 0, 1)
    components = DisjointSet(range(values.shape[1]))
    for left, right in zip(*np.nonzero(np.triu(correlations >= threshold, k=1)), strict=True):
        components.merge(int(left), int(right))
    return sorted(tuple(sorted(members)) for members in components.subsets() if len(members) > 1)


@dataclass
class BlockExchange:
    buckets: list
    eligible: object
    coverage: dict

    def within_support(self, supported):
        import numpy as np

        buckets = []
        eligible = np.zeros_like(self.eligible)
        outside, stranded = 0, 0
        for bucket in self.buckets:
            kept = bucket[supported[bucket].all(axis=1)]
            outside += len(bucket) - len(kept)
            if len(kept) > 1:
                buckets.append(kept)
                eligible[kept] = True
            else:
                stranded += len(kept)
        return BlockExchange(
            buckets,
            eligible,
            dict(
                eligible_groups=sum(map(len, buckets)),
                eligible_rows=int(eligible.sum()),
                outside_training_support_groups=outside,
                lost_compatible_donor_groups=stranded,
            ),
        )

    def orders(self, repeats, seed):
        import numpy as np

        rng = np.random.default_rng(seed)
        for _ in range(repeats):
            order = np.arange(len(self.eligible), dtype=np.intp)
            for bucket in self.buckets:
                cycle = bucket[rng.permutation(len(bucket))]
                order[cycle] = np.roll(cycle, 1, axis=0)
            yield order

    def weighted_orders(self, repeats, seed):
        """Collapse identical donor maps while preserving their Monte Carlo weights."""
        import numpy as np

        if not self.buckets:
            return []
        counts = Counter(order.tobytes() for order in self.orders(repeats, seed))
        return [(np.frombuffer(key, dtype=np.intp), count) for key, count in counts.items()]


def block_exchange(rows, groups, roles, within_element, *, strata=None):
    """Exchange complete blocks between different groups with matching row roles."""
    import numpy as np

    if within_element:
        from ase.data import atomic_numbers

    blocks = defaultdict(list)
    for index, group in enumerate(groups):
        blocks[group].append(index)
    by_signature = defaultdict(list)
    excluded = defaultdict(int)
    for group in sorted(blocks):
        block = blocks[group]
        if strata is not None and any(strata[i] is None for i in block):
            excluded["outside_conditioning_support"] += 1
            continue
        metals = {rows[i].element for i in block}
        if within_element and (
            len(metals) != 1 or not all(atomic_numbers.get(metal) for metal in metals)
        ):
            excluded["missing_or_mixed_element"] += 1
            continue
        metal = next(iter(metals)) if within_element else None
        explicit = [roles.get(rows[i].sample_id) for i in block]
        if any(role is not None for role in explicit):
            row_roles = explicit
            role_source = "declared"
        elif len(block) == 1:
            row_roles = [rows[block[0]].species or ""]
            role_source = "single_row"
        else:
            row_roles = [rows[i].species for i in block]
            role_source = "species"
        if None in row_roles or len(set(row_roles)) != len(block):
            excluded["ambiguous_row_roles"] += 1
            continue
        ordered = sorted(zip(row_roles, block, strict=True))
        signature = (role_source, tuple(role for role, _ in ordered), metal)
        if strata is not None:
            signature += (tuple(strata[index] for _, index in ordered),)
        by_signature[signature].append([index for _, index in ordered])

    buckets = []
    eligible = np.zeros(len(rows), dtype=bool)
    for bucket in by_signature.values():
        if len(bucket) == 1:
            excluded["no_compatible_donor"] += 1
            continue
        indices = np.asarray(bucket)
        buckets.append(indices)
        eligible[indices] = True
    return BlockExchange(
        buckets,
        eligible,
        dict(
            eligible_groups=sum(map(len, buckets)),
            eligible_rows=int(eligible.sum()),
            total_groups=len(blocks),
            total_rows=len(rows),
            excluded_groups=dict(excluded),
            donor_buckets=len(buckets),
            groups_in_two_block_buckets=sum(len(bucket) for bucket in buckets if len(bucket) == 2),
        ),
    )


def conditioning_strata(train, held, columns, bins):
    """Assign donor-matching bins using training quantiles and training support."""
    import numpy as np

    train = train[:, columns]
    held = held[:, columns]
    low, high = train.min(axis=0), train.max(axis=0)
    inside = ((held >= low) & (held <= high)).all(axis=1)
    cuts = []
    for index, column in enumerate(train.T):
        distinct = np.unique(column)
        if len(distinct) <= bins:
            cuts.append(distinct[:-1] * 0.5 + distinct[1:] * 0.5)
        else:
            candidates = np.quantile(column, np.arange(1, bins) / bins)
            cuts.append(
                np.unique(candidates[(low[index] < candidates) & (candidates < high[index])])
            )
    assignments = np.column_stack(
        [np.searchsorted(cut, col, side="right") for cut, col in zip(cuts, held.T, strict=True)]
    )
    return (
        [
            tuple(row) if supported else None
            for row, supported in zip(assignments, inside, strict=True)
        ],
        [
            dict(minimum=float(a), maximum=float(b), cut_points=cut.tolist())
            for a, b, cut in zip(low, high, cuts, strict=True)
        ],
    )


def group_means(values, groups, weights=None):
    import numpy as np

    _, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if weights is not None:
        # Normalize separately in each group before treating groups as equally weighted.
        maximum = np.zeros(len(sizes))
        np.maximum.at(maximum, inverse, weights)
        relative = weights / maximum[inverse]
        return np.bincount(inverse, weights=values * relative) / np.bincount(
            inverse, weights=relative
        )
    return np.bincount(inverse, weights=values) / sizes


def error_summary(errors, groups, weights=None):
    import numpy as np

    values = group_means(errors, groups, weights)
    return dict(
        rows=len(errors),
        groups=len(values),
        group_mae=float(values.mean()) if len(values) else None,
        row_mae=float(errors.mean()) if len(errors) else None,
        row_rmse=float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else None,
    )


def group_error_records(residuals, baseline, groups, weights, outside, overlap, folds):
    """Expose the group losses that contribute equally to the reported MAE."""
    import numpy as np

    identities, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    model_mae = group_means(np.abs(residuals), groups, weights)
    median_mae = group_means(baseline, groups, weights)
    signed = group_means(residuals, groups, weights)
    outside_counts = np.bincount(inverse[outside], minlength=len(identities)).tolist()
    overlap_counts = (
        [None] * len(identities)
        if overlap is None else np.bincount(inverse[overlap], minlength=len(identities)).tolist()
    )
    return [
        dict(
            group=identity,
            fold=folds[identity],
            rows=count,
            model_mae=model,
            training_median_mae=median,
            delta_mae=model - median,
            mean_prediction_minus_label=bias,
            outside_selected_marginal_rows=outside_count,
            exact_training_vector_overlap_rows=overlap_count,
        )
        for identity, count, model, median, bias, outside_count, overlap_count in zip(
            identities.tolist(), sizes.tolist(), model_mae.tolist(), median_mae.tolist(),
            signed.tolist(), outside_counts, overlap_counts, strict=True,
        )
    ]


def paired_effect(deltas, groups, repeats, level, seed, scope, *, weights=None):
    """Resample paired group losses conditional on the realized fits and perturbations."""
    import numpy as np

    values = group_means(deltas, groups, weights)
    result = dict(rows=len(deltas), groups=len(values), delta_group_mae=None, interval=None)
    if len(values) < 2:
        result.update(status="insufficient_groups", interval_status="insufficient_groups")
        return result
    result.update(status="descriptive", delta_group_mae=float(values.mean()))
    if repeats and len(values) >= 6:
        # Keep peak allocation bounded independently of the number of draws.
        rng = np.random.default_rng(seed)
        draws = np.empty(repeats)
        chunk_size = min(64, max(1, 262144 // len(values)))
        for start in range(0, repeats, chunk_size):
            stop = min(start + chunk_size, repeats)
            indices = rng.integers(len(values), size=(stop - start, len(values)))
            draws[start:stop] = values[indices].mean(axis=1)
        tail = (1 - level) / 2
        low, high = np.quantile(draws, [tail, 1 - tail])
        result["interval"] = dict(
            lower=float(low),
            upper=float(high),
            level=level,
            draws=repeats,
            status="conditional_group_bootstrap"
            if scope == "independent_test"
            else "descriptive_resampling_range",
        )
    result["interval_status"] = (
        result["interval"]["status"]
        if result["interval"]
        else "insufficient_groups"
        if repeats
        else "disabled"
    )
    return result


def rank_stability(effects, comparisons):
    """Compare signed loss-increase ranks on common supported effects within one method."""
    from itertools import combinations

    from scipy.stats import spearmanr

    def compare(left, right):
        keys = sorted(left.keys() & right.keys())
        scores = [[order[key] for key in keys] for order in (left, right)]
        if len(keys) < 3 or any(len(set(values)) < 2 for values in scores):
            return dict(shared_effects=len(keys), spearman=None)
        return dict(shared_effects=len(keys), spearman=float(spearmanr(*scores).statistic))

    methods = sorted({effect["kind"] for effect in effects if effect["features"]})
    stability = {}
    for method in methods:
        primary = [effect for effect in effects if effect["kind"] == method]
        fold_scores = defaultdict(dict)
        for effect in primary:
            for fold in effect["by_fold"]:
                if fold["status"] == "descriptive":
                    fold_scores[fold["fold"]][tuple(effect["features"])] = fold["delta_group_mae"]
        ranked_folds = list(fold_scores.values())
        fold_count = len(ranked_folds)
        if fold_count > 12:
            ranked_folds = [ranked_folds[index * (fold_count - 1) // 11] for index in range(12)]
        pairs = [compare(left, right) for left, right in combinations(ranked_folds, 2)]
        valid = [pair for pair in pairs if pair["spearman"] is not None]
        scores = [pair["spearman"] for pair in valid]
        stability[method] = dict(
            folds_with_scores=fold_count,
            folds_used=len(ranked_folds),
            evaluated_fold_pairs=len(pairs),
            supported_fold_pairs=len(valid),
            minimum_common_effects=min((pair["shared_effects"] for pair in valid), default=None),
            spearman_range=[min(scores), max(scores)] if scores else None,
            holdout_comparisons={
                axis: compare(
                    _supported_scores(primary, method), _supported_scores(report["effects"], method)
                )
                for axis, report in comparisons.items()
                if "effects" in report
            },
        )
    return stability


def _supported_scores(effects, method):
    return {
        tuple(effect["features"]): effect["delta_group_mae"]
        for effect in effects
        if effect["kind"] == method and effect["status"] == "descriptive"
    }
