"""Grid-based profile likelihood with explicit threshold and truncation evidence."""

from scipy.stats import chi2


def profile_specs(parameters, profiles):
    indices = {parameter.id: i for i, parameter in enumerate(parameters)}
    if len({profile.parameter for profile in profiles}) != len(profiles):
        raise ValueError("profile_parameters_must_be_distinct")
    specs = []
    for profile in profiles:
        if profile.parameter not in indices:
            raise ValueError(f"unknown_profile_parameter:{profile.parameter}")
        index = indices[profile.parameter]
        parameter = parameters[index]
        if len(set(profile.values_ev)) != len(profile.values_ev) or any(
            not parameter.lower_ev <= x <= parameter.upper_ev for x in profile.values_ev
        ):
            raise ValueError(f"profile_grid_requires_distinct_in_bounds_values:{parameter.id}")
        specs.append((index, profile))
    return specs


def _edge(points, start, direction, bound, threshold):
    inside = points[start]
    x = inside["value_ev"]
    neighbor = start + direction
    if x == bound:
        return dict(value_ev=x, kind="parameter_bound")
    if not 0 <= neighbor < len(points):
        return dict(value_ev=x, kind="grid_edge")
    outside = points[neighbor]
    if outside["delta_chi_squared"] is None:
        return dict(value_ev=x, kind="failed_neighbor")
    low, high = inside["delta_chi_squared"], outside["delta_chi_squared"]
    crossing = x + (outside["value_ev"] - x) * (threshold - low) / (high - low)
    return dict(value_ev=crossing, kind="threshold_interpolated")


def summarize_profile(profile, parameter, points, best, diagnostics, nearby):
    threshold = float(chi2.ppf(profile.level, 1))
    optimum = best["chi_squared"]
    accepted = []
    for row in points:
        fit = row["estimate"]
        delta = fit["chi_squared"] - optimum if fit and fit["status"] == "converged" else None
        row["delta_chi_squared"] = delta
        accepted.append(delta is not None and delta <= threshold)

    starts = [i for i, flag in enumerate(accepted) if flag and (i == 0 or not accepted[i - 1])]
    stops = [
        i
        for i, flag in enumerate(accepted)
        if flag and (i + 1 == len(points) or not accepted[i + 1])
    ]
    regions = [
        dict(
            lower=_edge(points, first, -1, parameter.lower_ev, threshold),
            upper=_edge(points, last, 1, parameter.upper_ev, threshold),
        )
        for first, last in zip(starts, stops, strict=True)
    ]
    lower_objective = any(
        row["delta_chi_squared"] is not None
        and row["delta_chi_squared"] < -max(1e-7, abs(optimum) * 1e-8)
        for row in points
    )
    regular = bool(
        diagnostics
        and diagnostics["status"] == "full_local_rank"
        and diagnostics["step_stable"]
        and not diagnostics["parameters_near_bounds"]
        and not nearby
        and not lower_objective
        and len(regions) == 1
        and all(x["kind"] == "threshold_interpolated" for x in regions[0].values())
        and all(row["delta_chi_squared"] is not None for row in points)
    )
    return dict(
        parameter=parameter.id,
        status="lower_objective_found" if lower_objective else "sampled",
        nominal_level=profile.level,
        delta_chi_squared_threshold=threshold,
        regions_ev=regions,
        confidence_interpretation="nominal_asymptotic" if regular else "diagnostic_threshold_only",
        points=points,
    )
