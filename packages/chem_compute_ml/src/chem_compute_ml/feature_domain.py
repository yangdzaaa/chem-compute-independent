"""Train-only feature support for grouped regression."""

from collections import defaultdict


def fit_feature_domain(rows):
    import numpy as np
    from scipy.spatial import cKDTree

    from chem_compute_ml.split_calibration import components

    groups = components(rows)
    if len(set(groups)) < 3:
        return {"status": "insufficient_training_groups", "groups": len(set(groups))}
    values = np.asarray([row.values for row in rows], dtype=float)
    center = np.median(values, axis=0)
    scale = np.ptp(values, axis=0)
    scale[scale == 0] = 1
    standardized = (values - center) / scale
    if not np.isfinite(standardized).all() or not np.isfinite(scale).all():
        raise ValueError("nonfinite_feature_domain")
    maxima = defaultdict(float)
    group_index = np.asarray(groups)
    for group in set(groups):
        held = group_index == group
        other = cKDTree(standardized[~held])
        distance, _ = other.query(standardized[held])
        maxima[group] = float(max(distance))
    return dict(
        status="available",
        method="range_scaled_leave_group_out_nearest_distance_v1",
        center=center.tolist(),
        scale=scale.tolist(),
        reference=np.unique(standardized, axis=0).tolist(),
        groups=len(maxima),
        radius=max(maxima.values()),
    )


def feature_support(model, values, report):
    import numpy as np
    from scipy.spatial import cKDTree

    available = model.get("status") == "available"
    distance = [None] * len(values)
    if available:
        if model.get("method") != "range_scaled_leave_group_out_nearest_distance_v1":
            raise ValueError("unknown_feature_domain_method")
        standardized = (np.asarray(values, dtype=float) - model["center"]) / model["scale"]
        if not np.isfinite(standardized).all():
            raise ValueError("nonfinite_feature_domain")
        distance, _ = cKDTree(model["reference"]).query(standardized)
    for row, dist in zip(report, distance, strict=True):
        outside = bool(row["outside_features"]) or (dist is not None and dist > model["radius"])
        row.update(
            status="outside" if outside else "inside" if available else "unverified",
            nearest_distance=float(dist) if dist is not None else None,
        )
