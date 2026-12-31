"""Source-bound, descriptive MSD regression; no automatic diffusion acceptance."""

from __future__ import annotations

import importlib.metadata
import math
import re
import sys
from bisect import bisect_left, bisect_right
from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chem_compute_md.xvg_headers import XvgHeaders, msd_evidence

PROFILE_ID = "md.msd.linear-fit-diagnostics.v1"
MAX_ROWS = 250_000
MAX_DISPLAY_POINTS = 512
_TIME_SECONDS = {"fs": 1e-15, "ps": 1e-12, "ns": 1e-9, "s": 1.0}
_MSD_CM2 = {"nm^2": 1e-14, "angstrom^2": 1e-16, "m^2": 1e4}


class MsdFitParameters(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    dimensions: int = Field(ge=1, le=3)
    time_unit: Literal["fs", "ps", "ns", "s"]
    msd_unit: Literal["nm^2", "angstrom^2", "m^2"]
    fit_start: float = Field(ge=0, allow_inf_nan=False)
    fit_end: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def increasing_window(self) -> MsdFitParameters:
        if self.fit_end <= self.fit_start:
            raise ValueError("msd_fit_window_must_increase")
        return self


def _base(parameters: MsdFitParameters) -> dict[str, Any]:
    return {
        "profile_id": PROFILE_ID,
        "parameters": {
            **parameters.model_dump(),
            "interval": "inclusive",
            "time_origin": "lag_from_reference",
            "regression": "unweighted_ols_with_intercept",
            "minimum_fit_points": 3,
            "maximum_raw_rows": MAX_ROWS,
            "maximum_display_points": MAX_DISPLAY_POINTS,
        },
        "status": "unavailable",
        "qualification": "not_evaluated",
        "limitations": [
            "diffusive_regime_not_selected_or_qualified",
            "correlated_msd_no_ols_confidence_interval",
            "sampling_replicates_pbc_finite_size_not_qualified",
            "log_log_exponent_is_descriptive_not_acceptance",
        ],
    }


def inclusive_lag_bounds(start: float, end: float) -> tuple[float, float]:
    """Include the adjacent floats at verified or explicitly supplied lag endpoints."""
    return math.nextafter(start, -math.inf), math.nextafter(end, math.inf)


def fit_msd(time: list[Any], msd: list[Any], parameters: MsdFitParameters) -> dict[str, Any]:
    """Fit all selected raw points; downsample only diagnostic display arrays."""
    parameters = MsdFitParameters.model_validate(parameters.model_dump())
    result = _base(parameters)
    if len(time) != len(msd) or len(time) > MAX_ROWS:
        return {**result, "reason": "invalid_or_excessive_point_count"}
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= sys.float_info.max
        for values in (time, msd)
        for v in values
    ):
        return {**result, "reason": "invalid_msd_values"}
    if any(b <= a for a, b in pairwise(time)):
        return {**result, "reason": "time_not_strictly_increasing"}
    if len(time) < 3:
        return {**result, "reason": "too_few_fit_points"}
    # Two rounding neighborhoods must not consume a sampled lag interval.
    # Only then can we include a boundary computed one float away (e.g. .1 * 3).
    if any(b - a <= math.ulp(a) + math.ulp(b) for a, b in pairwise(time)):
        return {**result, "reason": "insufficient_lag_precision"}
    low, high = inclusive_lag_bounds(time[0], time[-1])
    if parameters.fit_start < low or parameters.fit_end > high:
        return {**result, "reason": "fit_window_outside_data"}
    start, end = inclusive_lag_bounds(parameters.fit_start, parameters.fit_end)
    first, stop = bisect_left(time, start), bisect_right(time, end)
    if stop - first < 3:
        return {**result, "reason": "too_few_fit_points"}
    try:
        import numpy as np
        from scipy.stats import linregress
    except ImportError:
        return {
            **result,
            "reason": "msd_fit_dependencies_unavailable",
            "dependency_hint": "chem-compute-md[sampling] (numpy, scipy)",
        }
    result["software_versions"] = {
        name: importlib.metadata.version(name) for name in ("numpy", "scipy")
    }
    try:
        with np.errstate(all="raise"):
            x = np.asarray(time[first:stop], dtype=float)
            y = np.asarray(msd[first:stop], dtype=float)
            relative = x - x[0]
            fit = linregress(relative, y)
            slope = float(fit.slope)
            intercept = float(fit.intercept - slope * x[0])
            if not math.isfinite(slope):
                raise ValueError("nonfinite_msd_fit")
            if slope < 0:
                # Preserve the diagnostic for unbiased signed aggregation, never as a D.
                return {
                    **result,
                    "reason": "negative_msd_slope",
                    "slope": slope,
                    "slope_unit": f"{parameters.msd_unit}/{parameters.time_unit}",
                }
            predicted = slope * relative + fit.intercept
            residuals = y - predicted
            rmse = float(np.linalg.norm(residuals) / np.sqrt(len(x)))
            factor = _MSD_CM2[parameters.msd_unit] / _TIME_SECONDS[parameters.time_unit]
            candidate = slope / (2 * parameters.dimensions) * factor
            r2 = float(fit.rvalue**2) if np.ptp(y) > 0 else None
            positive = (x > 0) & (y > 0)
            exponent = None
            log_points = []
            if positive.sum() >= 3:
                lx, ly = np.log10(x[positive]), np.log10(y[positive])
                # Logarithms can collapse adjacent but distinguishable raw lags.
                if np.all(np.diff(lx) > 0):
                    exponent = float(linregress(lx - lx[0], ly).slope)
                log_indices = np.linspace(
                    0, len(lx) - 1, min(len(lx), MAX_DISPLAY_POINTS), dtype=int
                )
                log_points = [[float(lx[i]), float(ly[i])] for i in log_indices]
            numeric = [slope, intercept, rmse, candidate, *predicted, *residuals]
            numeric += [v for v in (r2, exponent) if v is not None]
            if not all(math.isfinite(v) for v in numeric):
                raise ValueError("nonfinite_msd_fit")
            indices = np.linspace(0, len(x) - 1, min(len(x), MAX_DISPLAY_POINTS), dtype=int)
            return {
                **result,
                "status": "estimated",
                "sample_count": len(time),
                "fit_count": len(x),
                "actual_fit_window": [float(x[0]), float(x[-1])],
                "slope": slope,
                "slope_unit": f"{parameters.msd_unit}/{parameters.time_unit}",
                "intercept": intercept,
                "r_squared": r2,
                "residual_rmse": rmse,
                "candidate_diffusion_cm2_s": candidate,
                "unit_conversion": {
                    "formula": "slope / (2 * dimensions) * msd_per_time_to_cm2_s",
                    "msd_per_time_to_cm2_s": factor,
                    "output_unit": "cm^2/s",
                },
                "fit_line": [[float(x[i]), float(predicted[i])] for i in (0, len(x) - 1)],
                "residual_points": [[float(x[i]), float(residuals[i])] for i in indices],
                "diagnostic_display_sampled": len(x) > MAX_DISPLAY_POINTS,
                "log_log_exponent": exponent,
                "log_log_count": int(positive.sum()),
                "log_log_points": log_points,
            }
    except (ValueError, FloatingPointError, OverflowError):
        return {**result, "reason": "numerical_fit_failed"}


def xvg_msd_fit(
    rows: list[list[float]],
    *,
    parameters: MsdFitParameters,
    source_sha256: str,
    sample_count: int,
    legends: dict[int, str],
    limit_exceeded: bool = False,
    headers: XvgHeaders | None = None,
    series_index: int | None = None,
) -> dict[str, Any]:
    """Bind the raw fit to a single selected series and the original declarations."""
    index = 0 if series_index is None else series_index
    if type(index) is not int or index < 0:
        raise ValueError("invalid_msd_series_index")
    native = {"status": "not_used", "reason": "independent_explicit_fit"}
    label = legends.get(index, "")
    match = re.search(r"\bD\[.*?\]\s*=\s*([^\s(]+)", label)
    if match:
        try:
            if not math.isfinite(float(match[1])):
                native = {"status": "nonfinite", "reason": "native_diffusion_not_finite"}
        except ValueError:
            native = {"status": "unparsed", "reason": "native_diffusion_not_parsed"}
    base = {
        **_base(parameters),
        "source_sha256": source_sha256,
        "sample_count": sample_count,
        "native_fit": native,
    }
    if limit_exceeded or len(rows) != sample_count or sample_count > MAX_ROWS:
        return {**base, "reason": "raw_statistics_limit_exceeded"}
    if series_index is None and any(len(row) != 2 for row in rows):
        return {**base, "reason": "expected_single_static_atom_group"}
    if any(len(row) <= index + 1 for row in rows):
        return {**base, "reason": "xvg_msd_series_not_found"}
    if rows and any(i + 1 >= len(rows[0]) for i in legends):
        return {**base, "reason": "xvg_msd_series_mismatch"}
    evidence, reason = msd_evidence(
        headers or XvgHeaders(values={f"s{i}": v for i, v in legends.items()}),
        index,
        parameters.time_unit,
        parameters.msd_unit,
        parameters.dimensions,
    )
    base["header_evidence"] = evidence
    if reason is not None:
        return {**base, "reason": reason}
    return {**base, **fit_msd([r[0] for r in rows], [r[index + 1] for r in rows], parameters)}


def cubic_size_sensitivity(spec, parameters, fit):
    """Report the hydrodynamic term separately from an unqualified MSD fit."""
    import numpy as np
    from scipy.constants import Boltzmann

    cell = np.asarray(spec["cell_nm"], dtype=float)
    temp = spec["temperature_k"]
    viscosity = spec["shear_viscosity_mpa_s"]
    if (
        parameters.dimensions != 3
        or spec["geometry"] != "homogeneous_bulk_cubic_pbc"
        or cell.shape != (3, 3)
        or not np.isfinite(cell).all()
        or not np.isfinite([temp, viscosity]).all()
        or min(temp, viscosity) <= 0
        or not spec["viscosity_source_ref"].strip()
        or not spec["cell_source_ref"].strip()
    ):
        raise ValueError(
            "finite_size needs 3D cubic bulk PBC, positive T and viscosity, and source references"
        )
    scale = np.linalg.norm(cell[0])
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("finite_size needs a positive cubic box length")
    normalized = cell / scale
    if np.linalg.det(normalized) <= 0 or not np.allclose(
        normalized @ normalized.T, np.eye(3), rtol=0, atol=1e-5
    ):
        raise ValueError("finite_size needs a cubic cell with three equal orthogonal vectors")
    # mPa s * nm -> Pa s * m, and m²/s -> cm²/s.
    correction = 2.837297 * Boltzmann * temp * 1e16 / (6 * math.pi * viscosity * scale)
    candidate = fit["candidate_diffusion_cm2_s"]
    relative = correction / candidate if candidate > 0 else None
    if not math.isfinite(correction) or (relative is not None and not math.isfinite(relative)):
        raise ValueError("nonfinite hydrodynamic finite-size term")
    return dict(
        status="sensitivity_only",
        additive_term_cm2_s=correction,
        term_over_candidate=relative,
        box_length_nm=float(scale),
        temperature_k=temp,
        shear_viscosity_mpa_s=viscosity,
        viscosity_source_ref=spec["viscosity_source_ref"],
        cell_source_ref=spec["cell_source_ref"],
        source_doi="10.1021/jp0477147",
        scope="Yeh-Hummer additive hydrodynamic term for a declared fixed cubic bulk cell. "
        "Valid diffusion, viscosity and periodic boundary conditions require independent evidence.",
    )
