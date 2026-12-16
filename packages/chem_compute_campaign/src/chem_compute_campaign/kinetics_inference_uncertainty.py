"""Local linear uncertainty in the declared measurement error spaces."""

import math

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import chi2, norm


def parameter_uncertainty(diagnostics, best, nearby, n_rows, n_parameters, profiles=()):
    degrees = n_rows - n_parameters
    result = {
        "status": "available",
        "residual_degrees_of_freedom": degrees,
        "noise_scale": "declared_observation_standard_deviations",
        "reduced_chi_squared": best["chi_squared"] / degrees if degrees > 0 else None,
    }
    if best["status"] != "converged":
        result["status"] = "fit_unresolved"
    elif any(profile["status"] == "lower_objective_found" for profile in profiles):
        result["status"] = "profile_found_lower_objective"
    elif diagnostics.get("rank") != n_parameters:
        result["status"] = "rank_deficient_or_unavailable"
    elif degrees <= 0:
        result["status"] = "insufficient_residual_degrees_of_freedom"
    elif diagnostics["parameters_near_bounds"]:
        result["status"] = "boundary_optimum"
    elif nearby:
        result["status"] = "multiple_near_optima"
    elif not diagnostics["step_stable"] or diagnostics["status"] == "weak_sensitivity":
        result["status"] = "weak_or_unstable_sensitivity"
    if result["status"] != "available":
        return result

    jac = np.asarray(diagnostics["weighted_jacobian_per_ev"])
    # Column normalization avoids conditioning on the numerical units or bounds.
    scales = np.linalg.norm(jac, axis=0)
    _, singular, vectors = np.linalg.svd(jac / scales, full_matrices=False)
    if singular[-1] <= singular[0] * np.finfo(float).eps * max(jac.shape):
        result["status"] = "numerically_singular_covariance"
        return result
    factor = (vectors.T / singular) / scales[:, None]
    sd = np.linalg.norm(factor, axis=1)
    covariance = factor @ factor.T
    correlation = (factor / sd[:, None]) @ (factor / sd[:, None]).T
    if not np.isfinite(covariance).all() or np.any(sd <= 0) or not np.isfinite(correlation).all():
        result["status"] = "nonfinite_or_unresolved_covariance"
        return result
    return dict(
        result,
        parameter_order=diagnostics["parameter_order"],
        covariance_ev2=covariance.tolist(),
        correlation=np.clip(correlation, -1, 1).tolist(),
        standard_error_ev=dict(zip(diagnostics["parameter_order"], sd.tolist(), strict=True)),
    )


def joint_prediction_check(
    standardized_residuals, standardized_gradients, covariance, noise, level
):
    """Check one complete held-out error block in the declared error spaces."""
    with np.errstate(over="ignore", invalid="ignore"):
        predictive_covariance = (
            noise + standardized_gradients @ covariance @ standardized_gradients.T
        )
    if not np.isfinite(predictive_covariance).all():
        return dict(status="numerically_unresolved")
    try:
        factor = cholesky(predictive_covariance, lower=True)
        whitened = solve_triangular(factor, standardized_residuals, lower=True)
    except (ValueError, np.linalg.LinAlgError):
        return dict(status="numerically_unresolved")
    with np.errstate(over="ignore", invalid="ignore"):
        distance_sq = float(whitened @ whitened)
    if not math.isfinite(distance_sq):
        return dict(status="numerically_unresolved")
    dimensions = len(whitened)
    threshold = float(chi2.isf(1 - level, dimensions))
    return dict(
        status="estimated",
        n_observations=dimensions,
        mahalanobis_squared=distance_sq,
        nominal_threshold=threshold,
        within_nominal_region=distance_sq <= threshold,
    )


def observation_interval(center, gradient, covariance, measurement_sigma, level, log_space):
    variance = float(gradient @ covariance @ gradient)
    if not math.isfinite(variance) or variance < 0:
        raise ValueError("invalid_delta_method_variance")
    model_sigma = math.sqrt(variance)
    observation_sigma = math.hypot(model_sigma, measurement_sigma)
    critical = float(norm.isf((1 - level) / 2))

    def edges(sigma):
        lower, upper = center - critical * sigma, center + critical * sigma
        values = [math.exp(lower), math.exp(upper)] if log_space else [lower, upper]
        if not all(map(math.isfinite, values)) or (log_space and values[0] <= 0):
            raise ValueError("prediction_interval_outside_float_range")
        return values

    return dict(
        mean_response_interval=edges(model_sigma),
        future_observation_interval=edges(observation_sigma),
        model_sigma_in_error_space=model_sigma,
        future_observation_sigma_in_error_space=observation_sigma,
    )
