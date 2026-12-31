"""Revisit complete archived Green-Kubo curves, never the displayed page."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .trajectory_state import ANALYSIS_REFS
from .transport_properties import (
    Record,
    _integral,
    _interval_mask,
    _period_roundoff,
    _replica_summary,
    _si_factor,
    plateau_statistics,
)


def _validate_curve(curve: Record, kind: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Check support and independently recover each coefficient from the stored ACF."""
    if curve.get("method") != "green_kubo" or curve.get("property") != kind or "replicas" in curve:
        raise ValueError("supply single-run Green-Kubo archives of the requested property")
    current = kind == "conductivity"
    components = ["jx", "jy", "jz"] if current else ["xy", "xz", "yz"]
    raw = "(e nm/ps)^2" if current else "bar^2"
    if (
        curve["components"] != components
        or curve["correlation_components"] != components
        or curve["units"] != ("S/m" if current else "mPa*s")
        or curve["correlation_units"] != raw
        or curve["cumulative_integral_units"] != raw + " ps"
    ):
        raise ValueError("unexpected stored Green-Kubo components or units")
    source = curve["current_source" if current else "shear_source"]
    n = source["selected_rows"]
    time = np.asarray(curve["lag_ps"], dtype=float)
    if (
        time.ndim != 1
        or not 2 <= len(time) <= 1025
        or n < 16
        or n <= len(time)
        or not np.isfinite(time).all()
        or time[1] <= 0
        or not np.allclose(time, np.arange(len(time)) * time[1], rtol=1e-12, atol=0)
        or curve["lag_pair_counts"] != [n - i for i in range(len(time))]
        or curve.get("curve_page", {}).get("total", len(time)) != len(time)
    ):
        raise ValueError("require complete stored Green-Kubo lag support and pair counts")
    first, last = source["observed_window_ps"]
    if not np.isclose((last - first) / (n - 1), time[1], rtol=1e-10, atol=0):
        raise ValueError("stored lag axis disagrees with the source time interval")
    acf, integral, running = [
        np.asarray(curve[key], float)
        for key in ("correlation", "cumulative_integral", "running_estimate")
    ]
    if any(a.shape != (len(time), 3) or not np.isfinite(a).all() for a in (acf, integral, running)):
        raise ValueError("invalid Green-Kubo curve shape or values")
    factor = _si_factor(curve)
    if (
        source.get("volume_nm3", curve["volume_nm3"]) != curve["volume_nm3"]
        or not np.isclose(factor, curve["integral_to_estimate_factor"], rtol=1e-12, atol=0)
        or not np.allclose(integral, _integral(time, acf), rtol=1e-12, atol=0)
        or not np.allclose(running, integral * factor, rtol=1e-12, atol=0)
        or curve["estimate"] != running[-1].tolist()
    ):
        raise ValueError("stored running estimates disagree with the measured correlation or units")
    return time, running


def _identities(source: Record) -> set[str]:
    keys = {
        source.get(key)
        for key in ("source_sha256", "shear_history_sha256", "current_history_sha256")
    }
    keys.update(s["source_sha256"] for s in source.get("segments", []))
    keys.update(s["log_sha256"] for s in source.get("lammps_runs", []))
    keys.discard(None)
    if not keys:
        raise ValueError("missing stored signal source identity")
    return {str(key) for key in keys}


def review_archives(resolve: Callable[[str], Path], saved: Record, options: Record) -> Record:
    """Use exactly the observed integration grid even for a later plateau window."""
    if set(options) - {
        "property",
        "plateau_window_ps",
        "plateau_tolerance",
        "curve_page",
        *ANALYSIS_REFS,
    }:
        raise ValueError("saved GK uses stored temperature, volume, lag support and signals")
    window = options.get("plateau_window_ps")
    tolerance = options.get("plateau_tolerance")
    if tolerance is not None and (window is None or not 0 < tolerance < np.inf):
        raise ValueError("a positive plateau_tolerance needs plateau_window_ps")
    kind = options["property"]
    rows = []
    comparable = []
    conditions = set()
    histories: dict[str, str] = {}
    repeated = []
    remaining = 32 * 1024**2
    for spec in saved["runs"]:
        with resolve(spec["path"]).open("rb") as handle:
            data = handle.read(remaining + 1)
        remaining -= len(data)
        if remaining < 0 or hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError("saved GK SHA-256 mismatch or combined archives exceed 32 MiB")
        try:
            archive = json.loads(data)
            curve = archive["result"]
            t, running = _validate_curve(curve, kind)
            source = curve["current_source" if kind == "conductivity" else "shear_source"]
            digests = _identities(source)
            refs = archive["readiness"]
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError("expected a complete single-file GK analysis.json") from exc
        identity = spec["replica_id"]
        conditions.add(
            (
                curve["temperature_k"],
                curve["volume_nm3"],
                *(
                    refs.get(key)
                    for key in ("topology_ref", "force_field_ref", "method_profile_ref")
                ),
                *(
                    source.get(key)
                    for key in (
                        "ordered_charges_sha256",
                        "ordered_ids_types_sha256",
                        "system_sha256",
                    )
                ),
            )
        )
        recorded = {
            key: curve.pop(key)
            for key in ("plateau", "block_uncertainty", "current_decomposition")
            if key in curve
        }
        if "paired_helfand" in curve:
            # Keep the original comparison distinct from any newly selected GK window.
            recorded["paired_helfand"] = {
                k: v
                for k, v in curve.pop("paired_helfand").items()
                if k not in ("lag_ps", "helfand_msd", "origin_counts", "curve_page")
            }
        rows.append(
            dict(
                id=identity,
                trajectory_ref=spec.get("trajectory_ref"),
                status="ok",
                result=curve,
                archive_sha256=spec["sha256"],
                recorded_statistics=recorded,
                recorded_references={key: refs.get(key) for key in ANALYSIS_REFS},
            )
        )
        count = 0
        values = curve["estimate"]
        if window is not None:
            first, last = source["observed_window_ps"]
            rounding = _period_roundoff(
                dict(first=first, previous=last, count=source["selected_rows"])
            )
            mask = _interval_mask(t, window, "Green-Kubo plateau", rounding)
            plateau = curve["plateau"] = plateau_statistics(t, running, mask, tolerance)
            count = plateau["lag_point_count"]
            values = plateau["mean"]
            t = t[: np.flatnonzero(mask)[-1] + 1]
        key = (
            "plateau_mean" if count else "endpoint",
            curve["units"],
            tuple(curve["components"]),
            count,
        )
        comparable.append((key, values, t))
        # Renaming a parent or splitting it into differently named segments
        # is not independent sampling. Exact repeated correlations also veto SEM.
        acf = np.asarray(curve["correlation"], dtype="<f8")
        acf[acf == 0] = 0
        digests.add(hashlib.sha256(acf).hexdigest())
        prior = next((histories[d] for d in sorted(digests) if d in histories), None)
        if prior:
            repeated.append([prior, identity])
        for digest in digests:
            histories.setdefault(digest, identity)
    result: Record = dict(
        method="green_kubo",
        property=kind,
        qualification="not_evaluated",
        replicas=rows,
        replica_count=len(rows),
        evaluated_replicas=len(rows),
        samples_appended=0,
        limitations="No new trajectory reads. Stored block errors and decomposition refer only to the original statistic. Independence and equilibration are not verified.",
    )
    if len(rows) == 1:
        return dict(result, replica_summary_status="single_run")
    for field in ("id", "trajectory_ref"):
        names = [(row[field] or "").strip().casefold() for row in rows]
        if not all(names):
            return dict(result, replica_summary_status="missing_" + field)
        if len(set(names)) != len(rows):
            return dict(result, replica_summary_status="reused_" + field)
    if repeated:
        return dict(result, replica_summary_status="reused_signal", repeated_replica_ids=repeated)
    if len(conditions) != 1:
        return dict(result, replica_summary_status="different_recorded_conditions")
    if not saved.get("independent_replicas"):
        return dict(result, replica_summary_status="independence_not_declared")
    reviewed = _replica_summary(result, comparable, [])
    if window is not None and "replica_summary" in reviewed:
        plateau = rows[0]["result"]["plateau"]
        reviewed["replica_summary"].update(
            plateau_lag_bounds_ps=plateau["lag_bounds_ps"],
            plateau_lag_point_count=plateau["lag_point_count"],
        )
    return reviewed
