"""Review complete file-based Green-Kubo curves, never the displayed page."""

import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .archive_bytes import read_pinned
from .trajectory_state import ANALYSIS_REFS
from .transport_properties import (
    Record,
    _block_uncertainty,
    _integral,
    _interval_mask,
    _period_roundoff,
    _replica_summary,
    _si_factor,
    compare_helfand,
    fit_helfand_moments,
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
        for key in (
            "source_sha256",
            "shear_history_sha256",
            "current_history_sha256",
            "source_edr_sha256",
        )
    }
    for segment in source.get("segments", []):
        keys.add(segment["source_sha256"])
        keys.add(segment.get("shear_history_sha256"))
        keys.add(segment.get("source_edr_sha256"))
    keys.update(s["log_sha256"] for s in source.get("lammps_runs", []))
    keys.discard(None)
    if not keys:
        raise ValueError("missing stored signal source identity")
    return {str(key) for key in keys}


def _refit_moments(
    curve: Record,
    previous: Record | None,
    time: NDArray[np.float64],
    mask: NDArray[np.bool_],
    window: list[float],
) -> Record:
    """Only stored total moment curves can be re-fitted, never old block or group slopes."""
    if not previous:
        raise ValueError("paired_helfand requires complete measured moments in every saved run")
    kind = curve["property"]
    unit = "bar^2 ps^2" if kind == "viscosity" else "e^2 nm^2"
    msd = np.asarray(previous.get("helfand_msd"), dtype=float)
    if (
        previous.get("method") != "einstein_helfand"
        or previous.get("property") != kind
        or previous.get("units") != curve["units"]
        or previous.get("components") != curve["components"]
        or previous.get("helfand_msd_units") != unit
        or previous.get("lag_sampling") != "uniform_observed_origins"
        or previous.get("lag_ps") != curve["lag_ps"]
        or previous.get("origin_counts") != curve["lag_pair_counts"]
        or msd.shape != (len(time), 3)
        or not np.isfinite(msd).all()
        or np.any(msd < 0)
        or np.any(msd[0] != 0)
    ):
        raise ValueError("stored Helfand moments, units or origin support do not match GK")
    counts = np.asarray(previous["origin_counts"], dtype=np.int64)
    fit = fit_helfand_moments(
        kind, curve["components"], window, time[mask], msd[mask], counts[mask]
    )
    fit.update(
        estimate=(np.asarray(fit["fit_slope"]) * (_si_factor(curve) / 2)).tolist(),
        units=curve["units"],
        origin_counts=previous["origin_counts"],
        lag_ps=previous["lag_ps"],
        lag_sampling=previous["lag_sampling"],
        helfand_msd=previous["helfand_msd"],
        mean_flux=previous.get("mean_flux"),
        refit_source="stored_total_moments",
    )
    return compare_helfand(fit, curve)


def _paired_summary(rows: list[Record]) -> Record:
    """Use the covariance within each run by differencing before estimating SEM."""
    summary: Record = dict(
        replica_count=len(rows),
        note="SEM and Student intervals across declared independent runs. Subtract paired coefficients within each run, not independent estimates across methods.",
    )
    for field in ("estimate", "estimate_minus_green_kubo"):
        samples = np.array([row["result"]["paired_helfand"][field] for row in rows])
        stats = _block_uncertainty(samples)
        summary[field] = dict(
            mean=samples.mean(axis=0).tolist(), sem=stats["sem"], ci95=stats["ci95"]
        )
    return summary


def _segmented_source(row: Record) -> Record:
    """Recover the measured clock and original file identities from shear_xvg.runs."""
    segments = row["segments"]
    count = 0
    for segment in segments:
        overlap = segment["boundary_duplicates"]
        count += segment["appended"]
        if (
            overlap not in (0, 1)
            or segment["appended"] + overlap != segment["selected_rows"]
            or segment["total"] != count
        ):
            raise ValueError("inconsistent stored GK segment counts")
    if not segments or count != row["samples"]:
        raise ValueError("missing or inconsistent stored shear segments")
    return dict(
        observed_window_ps=[
            segments[0]["observed_window_ps"][0],
            segments[-1]["observed_window_ps"][1],
        ],
        selected_rows=count,
        segments=segments,
    )


def _has_replica_mean(parent: Record) -> bool:
    """A new comparison label is not permission to pool the enclosed runs."""
    return bool(
        parent.get("replica_summary_status") == "descriptive_independent_replicas"
        and parent.get("replica_summary", {}).get("running", {}).get("status") == "matched_lags"
    )


def _archived_runs(
    resolve: Callable[[str], Path], saved: Record, kind: str
) -> Iterator[tuple[Record, Record, Record]]:
    """Open a report once, retaining per-run identities rather than its displayed mean."""
    budget = 32 * 1024**2
    batch = "runs" not in saved
    if "ensembles" in saved:
        specs = saved["ensembles"]
        if saved.get("independent_replicas"):
            raise ValueError("compare labeled collections without cross-condition pooling")
        if len({item["label"].casefold() for item in specs}) != len(specs):
            raise ValueError("use distinct labels for the saved ensembles")
    else:
        specs = [saved["ensemble"]] if batch else saved["runs"]
    total = 0
    for spec in specs:
        data = read_pinned(
            resolve(spec["path"]),
            spec["sha256"],
            budget,
            error="saved GK SHA-256 mismatch or combined archives exceed 32 MiB",
        )
        budget -= len(data)
        try:
            archive = json.loads(data)
            parent = archive["result"]
            refs = archive["readiness"]
            if not batch:
                if kind == "viscosity" and "segments" in parent:
                    parent["shear_source"] = _segmented_source(parent)
                yield spec, parent, refs
                continue
            rows = parent["replicas"]
            if (
                parent["method"] != "green_kubo"
                or parent["property"] != kind
                or not 1 <= len(rows) <= 16
                or len(rows) != parent["replica_count"]
                or len(rows) != parent["evaluated_replicas"]
            ):
                raise ValueError("require a complete GK ensemble of the requested property")
            total += len(rows)
            if total > 16:
                raise ValueError("compare at most 16 saved Green-Kubo curves in total")
            members = (
                [row["id"] for row in rows]
                if _has_replica_mean(parent) and not any("condition_label" in row for row in rows)
                else []
            )
            for row in rows:
                if row["status"] != "ok":
                    raise ValueError("incomplete GK ensemble member")
                curve = row["result"]
                if "segments" in row and kind == "viscosity":
                    curve["shear_source"] = _segmented_source(row)
                identity = dict(spec, replica_id=row["id"], trajectory_ref=row["trajectory_ref"])
                if "label" in spec:
                    identity["replica_id"] = f"{spec['label']}:{row['id']}"
                    identity["condition_label"] = spec["label"]
                    identity["member_id"] = row["id"]
                    identity["approved_members"] = members
                elif "condition_label" in row:
                    label = row["condition_label"]
                    group = parent.get("condition_summaries", {}).get(label, {})
                    identity.update(
                        condition_label=label,
                        member_id=row["member_id"],
                        approved_members=group.get("member_ids", [])
                        if _has_replica_mean(group)
                        else [],
                    )
                if parent.get("replica_summary_status") in {"reused_signal", "reused_shear_source"}:
                    identity["source_reused"] = True
                yield identity, curve, row.get("recorded_references", refs)
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError("expected complete file-based GK analysis.json") from exc


def review_archives(
    resolve: Callable[[str], Path], saved: Record, options: Record, *, paired: bool = False
) -> Record:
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
    if paired and window is None:
        raise ValueError("specify plateau_window_ps to refit paired saved runs")
    tolerance = options.get("plateau_tolerance")
    if tolerance is not None and (window is None or not 0 < tolerance < np.inf):
        raise ValueError("a positive plateau_tolerance needs plateau_window_ps")
    kind = options["property"]
    rows = []
    source_reused = False
    for spec, curve, refs in _archived_runs(resolve, saved, kind):
        source_reused |= spec.get("source_reused", False)
        try:
            t, running = _validate_curve(curve, kind)
            source = curve["current_source" if kind == "conductivity" else "shear_source"]
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(
                "expected full measured GK curves with original file provenance"
            ) from exc
        # A display alias must not replace a known parent, including in
        # older combined reports that retained the original run inside.
        parent = curve.get("trajectory_ref")
        supplied = spec.get("trajectory_ref")
        if parent and supplied and supplied.strip().casefold() != parent.strip().casefold():
            raise ValueError("trajectory_ref contradicts the stored Green-Kubo run")
        identity = spec["replica_id"]
        recorded = {
            key: curve.pop(key)
            for key in ("plateau", "block_uncertainty", "current_decomposition")
            if key in curve
        }
        previous = curve.pop("paired_helfand", None)
        if previous is not None:
            # Keep the original comparison distinct from any newly selected GK window.
            recorded["paired_helfand"] = {
                k: v
                for k, v in previous.items()
                if k not in ("lag_ps", "helfand_msd", "origin_counts", "curve_page")
            }
        rows.append(
            dict(
                id=identity,
                trajectory_ref=parent or supplied,
                status="ok",
                result=curve,
                archive_sha256=spec["sha256"],
                **{
                    key: spec[key]
                    for key in ("condition_label", "member_id", "approved_members")
                    if key in spec
                },
                recorded_statistics=recorded,
                recorded_references={key: refs.get(key) for key in ANALYSIS_REFS},
            )
        )
        if window is not None:
            first, last = source["observed_window_ps"]
            rounding = _period_roundoff(
                dict(first=first, previous=last, count=source["selected_rows"])
            )
            mask = _interval_mask(t, window, "Green-Kubo plateau", rounding)
            curve["plateau"] = plateau_statistics(t, running, mask, tolerance)
            if paired:
                curve["paired_helfand"] = _refit_moments(curve, previous, t, mask, window)
    return summarize_runs(
        kind,
        rows,
        saved.get("independent_replicas", False),
        archived=True,
        source_reused=source_reused,
    )


def _condition_summaries(kind: str, rows: list[Record]) -> Record:
    """Recompute within-condition errors on native grids, never from archived means."""
    groups: dict[str, list[Record]] = {}
    for row in rows:
        groups.setdefault(row["condition_label"], []).append(row)
    summaries: Record = {}
    for label, members in groups.items():
        ids = [row["member_id"] for row in members]
        approvals = [row.pop("approved_members", []) for row in members]
        original = [
            dict(
                id=row["member_id"],
                trajectory_ref=row["trajectory_ref"],
                result=row["result"],
                recorded_references=row["recorded_references"],
            )
            for row in members
        ]
        reviewed = summarize_runs(
            kind, original, all(group == ids for group in approvals), archived=True
        )
        entry = dict(
            member_ids=ids,
            replica_count=len(ids),
            replica_summary_status=reviewed["replica_summary_status"],
        )
        if summary := reviewed.get("replica_summary"):
            if summary["running"]["status"] == "matched_lags":
                entry["replica_summary"] = summary
            else:
                entry["replica_summary_status"] = "different_lag_pages"
        summaries[label] = entry
    return summaries


def summarize_runs(
    kind: str, rows: list[Record], independent: bool, *, archived: bool, source_reused: bool = False
) -> Record:
    """Guard both freshly read and replayed replica statistics with the same evidence."""
    comparable = []
    conditions = set()
    histories: dict[str, str] = {}
    repeated = []
    samples = 0
    for row in rows:
        identity = row["id"]
        curve = row["result"]
        refs = row["recorded_references"]
        source = curve["current_source" if kind == "conductivity" else "shear_source"]
        try:
            digests = _identities(source)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("incomplete recorded GK identities") from exc
        samples += source["selected_rows"]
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
                        "production_mdp_sha256",
                        "friction_per_ps",
                        "velocity_offset_ps",
                    )
                ),
            )
        )
        t = np.asarray(curve["lag_ps"])
        count = 0
        values = curve["estimate"]
        if plateau := curve.get("plateau"):
            count = plateau["lag_point_count"]
            values = plateau["mean"]
            t = t[t <= plateau["lag_bounds_ps"][-1]]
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
        samples_appended=0 if archived else samples,
        limitations="No new trajectory reads. Stored block errors and decomposition refer only to the original statistic. Independence and equilibration are not verified."
        if archived
        else "One measured current per seed. SEM requires independent parent runs and comparable conditions. Neither independence nor equilibrium was verified.",
    )
    if any("condition_label" in row for row in rows):
        result["limitations"] += (
            " Labeled collections use native lag grids. Only groups with prior replica statistics are rechecked for within-group SEM. Independence is not verified. No pooling across conditions."
        )
        return dict(
            result,
            replica_summary_status="condition_comparison_only",
            condition_summaries=_condition_summaries(kind, rows),
            repeated_replica_ids=repeated,
        )
    if len(rows) == 1:
        return dict(result, replica_summary_status="single_run")
    for field in ("id", "trajectory_ref"):
        names = [(row[field] or "").strip().casefold() for row in rows]
        if not all(names):
            return dict(result, replica_summary_status="missing_" + field)
        if len(set(names)) != len(rows):
            return dict(result, replica_summary_status="reused_" + field)
    # A legacy gk_saved.runs request may use display aliases. Retain
    # the original stream identity veto across further report replays.
    originals = [(row["result"].get("replica_id") or row["id"]).strip().casefold() for row in rows]
    if len(set(originals)) != len(rows):
        return dict(result, replica_summary_status="reused_replica_id")
    if repeated or source_reused:
        return dict(result, replica_summary_status="reused_signal", repeated_replica_ids=repeated)
    if len(conditions) != 1:
        return dict(result, replica_summary_status="different_recorded_conditions")
    if not independent:
        return dict(result, replica_summary_status="independence_not_declared")
    reviewed = _replica_summary(result, comparable, [])
    if "plateau" in rows[0]["result"] and "replica_summary" in reviewed:
        plateau = rows[0]["result"]["plateau"]
        reviewed["replica_summary"].update(
            plateau_lag_bounds_ps=plateau["lag_bounds_ps"],
            plateau_lag_point_count=plateau["lag_point_count"],
        )
        if "paired_helfand" in rows[0]["result"]:
            reviewed["replica_summary"]["paired_helfand"] = _paired_summary(rows)
    return reviewed
