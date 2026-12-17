"""Time-aligned local exposures and conditional surface kinetics."""

import math
from itertools import pairwise
from typing import Literal

import numpy as np
from ase.geometry import find_mic
from pydantic import Field

from .kinetic_handoff import Input, Name
from .md_profile import _correlation, _uniform_time_grid


class Exposure(Input):
    site_particle_ids: list[int] = Field(min_length=1)
    radius_nm: float = Field(gt=0)
    boundaries_ps: list[float] = Field(min_length=2)
    interpolation: Literal["left_hold"]
    sampling_ref: Name
    groups: list[list[int]] | None = None
    independent_groups_ref: Name | None = None
    max_sample_gap_ps: float | None = Field(default=None, gt=0)
    paired_covariance: bool = False


def _local(md, frame, site, cfg):
    cell = np.asarray(frame.cell())
    a, b, c = cell
    normal = np.cross(a, b)
    area = np.linalg.norm(normal)
    normal /= area
    radius = cfg.exposure.radius_nm
    if 2 * radius >= area / max(np.linalg.norm(a), np.linalg.norm(b)):
        raise ValueError("site_cylinder_self_overlap")
    xyz = np.asarray(frame.xyz_nm)
    relative = xyz[md.carbon + md.nitrogen] - xyz[site]
    relative -= np.rint(relative @ normal / (c @ normal))[:, None] * c
    z = relative @ normal
    _, distance = find_mic(relative - z[:, None] * normal, cell, pbc=[True, True, False])
    low, high = cfg.bin_nm
    inside = (
        (distance < radius)
        & (z >= low)
        & ((z <= high) if high == md.result.edges_nm[-1] else (z < high))
    )
    n = len(md.carbon)
    return np.array([inside[:n].sum(), inside[n:].sum()]) / (
        math.pi * radius**2 * (high - low) * 0.602214076
    )


def _summary(samples, groups, independent, products, duration, *, covariance, selectivity):
    def averages(key):
        return np.array([np.mean([samples[s][key] for s in group], axis=0) for group in groups])

    concentrations = averages("concentration")
    n = len(groups)
    sufficient = independent and n >= 3 and np.all((concentrations > 0).sum(0) >= 2)
    result = dict(
        uncertainty="paired_delete_one_group" if sufficient else "insufficient_evidence",
        groups=n,
        joint_fraction=float(averages("joint").mean()),
    )
    for field, names, label, error in [
        ("concentration", ["C", "N"], "concentration_mol_L", "concentration_sem_mol_L"),
        ("production", products, "production_per_site_s", "production_sem_per_site_s"),
        ("flux", next(iter(samples.values()))["steps"], "flux_per_site_s", "flux_sem_per_site_s"),
        ("coverage", next(iter(samples.values()))["surface"], "coverage", "coverage_sem"),
    ]:
        x = averages(field)
        result[label] = dict(zip(names, x.mean(0).tolist(), strict=True))
        if sufficient:
            result[error] = dict(zip(names, (x.std(0, ddof=1) / np.sqrt(n)).tolist(), strict=True))
    if sufficient:
        result["joint_fraction_sem"] = float(averages("joint").std(ddof=1) / np.sqrt(n))
    rates = averages("production")
    mean = rates.mean(0)
    resolution = averages("resolution")
    floor = dict(zip(products, resolution.mean(0).tolist(), strict=True))
    selection = selectivity(result["production_per_site_s"], products, floor)
    result["selectivity"] = selection["values"]
    result["selectivity_evidence"] = dict(selection, resolution_per_site_s=floor)
    leave_selectivity = None
    result["yield_per_site"] = dict(zip(products, (mean * duration).tolist(), strict=True))
    if sufficient:
        result["yield_sem"] = {
            k: v * duration for k, v in result["production_sem_per_site_s"].items()
        }
    if selection["values"] is not None and sufficient:
        leave = rates.sum(0) - rates
        limit = resolution.sum(0) - resolution
        if (leave >= 0).all() and (leave.sum(1) > limit.sum(1)).all():
            leave_selectivity = leave / leave.sum(1)[:, None]
            sem = leave_selectivity.std(0) * np.sqrt(n - 1)
            result["selectivity_sem"] = dict(zip(products, sem.tolist(), strict=True))
    if covariance:
        activities = averages("activity")
        result["activity"] = dict(zip(("C", "N"), activities.mean(0).tolist(), strict=True))
        reason = (
            "independence_unestablished"
            if not independent
            else ("too_few_groups" if n < 3 else "marker_seen_in_fewer_than_two_groups")
        )
        result["paired_window_uncertainty"] = dict(
            status="insufficient_evidence", reason=reason, covariance=None
        )
        if sufficient:
            steps = next(iter(samples.values()))["steps"]
            values = np.column_stack(
                (
                    concentrations,
                    activities,
                    averages("joint"),
                    averages("flux"),
                    rates,
                )
            )
            omitted = (values.sum(0) - values) / (n - 1)
            fields = [
                "concentration_mol_L:C",
                "concentration_mol_L:N",
                "activity:C",
                "activity:N",
                "joint_fraction",
                *(f"net_flux_per_site_s:{name}" for name in steps),
                *(f"net_production_per_site_s:{name}" for name in products),
            ]
            if leave_selectivity is not None:
                fields.extend(f"selectivity:{name}" for name in products)
                omitted = np.column_stack((omitted, leave_selectivity))
            result["paired_window_uncertainty"] = dict(
                status="paired_delete_one_group",
                fields=fields,
                covariance=(np.cov(omitted, rowvar=False, ddof=0) * (n - 1)).tolist(),
                selectivity_included=leave_selectivity is not None,
            )
    return result


def _window_intervals(times, boundaries, max_gap):
    if boundaries[0] < times[0] or boundaries[-1] > times[-1]:
        raise ValueError("local_exposure_window_outside_replica_support")
    starts = np.searchsorted(times, boundaries[:-1], side="right") - 1
    stops = np.searchsorted(times, boundaries[1:])
    first, last = int(starts[0]), int(stops[-1])
    if max_gap is None and (
        not np.array_equal(times[starts], boundaries[:-1])
        or not np.array_equal(times[stops], boundaries[1:])
    ):
        raise ValueError("observed_frame_boundaries_required")
    if max_gap is not None and np.any(np.diff(times[first : last + 1]) > max_gap):
        raise ValueError("local_exposure_window_contains_unresolved_gap")
    windows = []
    for (lo, hi), start, stop in zip(pairwise(boundaries), starts, stops, strict=True):
        spans = np.diff(times[start : stop + 1].clip(lo, hi))
        windows.append((slice(start - first, stop - first), spans * 1e-12))
    return first, last, windows


def _constant_activity_spans(activities, durations):
    starts = np.r_[0, np.flatnonzero(np.any(activities[1:] != activities[:-1], axis=1)) + 1]
    return activities[starts], np.add.reduceat(durations, starts)


def propagate(runs, source, cfg, net, solve, selectivity, absolute_tolerance):
    exp = cfg.exposure
    boundaries = exp.boundaries_ps
    if (
        cfg.standard_mol_L != 1.0
        or cfg.reference_state != "solution-1M"
        or not np.all(np.diff(boundaries) > 0)
        or not math.isclose(net.time_s, (boundaries[-1] - boundaries[0]) * 1e-12, abs_tol=0)
    ):
        raise ValueError("require_solution_1M_and_matching_observation_duration")
    seeds = [md.result.seed for md in runs]
    groups = exp.groups if exp.groups is not None else [[s] for s in seeds]
    if not all(groups) or sorted(s for g in groups for s in g) != sorted(seeds):
        raise ValueError("groups_must_partition_seeds")
    independent = (
        exp.independent_groups_ref if exp.groups else source.get("independent_replicas_ref")
    )
    if exp.groups and source.get("independent_replicas_ref"):
        raise ValueError("declare_independence_at_group_level_only")
    if not exp.groups and exp.independent_groups_ref:
        raise ValueError("explicit_group_membership_required")
    if len(set(exp.site_particle_ids)) != len(exp.site_particle_ids):
        raise ValueError("duplicate_site")
    strata = []
    clocks = []
    integrations = 0
    for sid in exp.site_particle_ids:
        index = runs[0].particle_ids.index(sid)
        if index not in runs[0].surface:
            raise ValueError("site_must_be_surface_particle")
        windows = [{} for _ in boundaries[1:]]
        for md in runs:
            r = md.result
            if not r.snapshots:
                raise ValueError("local_exposure_requires_aligned_coordinates")
            first, last, intervals = _window_intervals(
                np.asarray(r.time_ps), boundaries, exp.max_sample_gap_ps
            )
            trace = np.array([_local(md, f, index, cfg) for f in r.snapshots[first:last]])
            activities = np.asarray(
                [
                    [
                        cfg.activity(label, float(c))
                        for label, c in zip(("C", "N"), pair, strict=True)
                    ]
                    for pair in trace
                ]
            )
            cooccupied = (trace > 0).all(1)
            req = net.model_dump()
            dt = np.diff(r.time_ps)[first:last] * 1e-12
            regular = _uniform_time_grid(r.time_ps[first : last + 1])
            diag = {
                k: _correlation(x.astype(float, copy=False))
                if regular
                else {"status": "irregular_grid_correlation_unassessed"}
                for k, x in zip(("C", "N", "joint"), [*trace.T, cooccupied], strict=True)
            }
            for v in diag.values():
                if "statistical_inefficiency" in v:
                    v["effective_spacing_s"] = v["statistical_inefficiency"] * float(dt.mean())
            for w, (interval, times) in enumerate(intervals):
                values = trace[interval]
                window_activities = activities[interval]
                merged_activities, spans = _constant_activity_spans(window_activities, times)
                integrations += len(spans)
                extent = np.zeros(len(net.steps))
                produced = np.zeros(len(cfg.products))
                resolution = np.zeros(len(cfg.products))
                for pair, h in zip(merged_activities, spans, strict=True):
                    for label, activity in zip(("C", "N"), pair, strict=True):
                        req["species"][cfg.markers[label]]["activity"] = float(activity)
                    req["time_s"] = float(h)
                    out = solve(req, integrate_flux=True)
                    req["initial"] = out["coverage"]
                    extent += out["extent"]
                    produced += [out["yield_per_site"][k] for k in cfg.products]
                    resolution += [
                        max(absolute_tolerance, out["flux_resolution_per_site_s"][k] * h)
                        for k in cfg.products
                    ]
                windows[w][r.seed] = dict(
                    concentration=np.average(values, axis=0, weights=times),
                    activity=np.average(window_activities, axis=0, weights=times),
                    joint=np.average(cooccupied[interval], weights=times),
                    flux=extent / times.sum(),
                    production=produced / times.sum(),
                    resolution=resolution / times.sum(),
                    coverage=list(out["coverage"].values()),
                    surface=list(out["coverage"]),
                    steps=[s.ts for s in net.steps],
                )
            clocks.append(
                dict(
                    site_particle_id=sid,
                    seed=r.seed,
                    frame_spacing_s=float(dt.mean()),
                    max_frame_spacing_s=float(dt.max()),
                    correlation=diag,
                )
            )
        for i, samples in enumerate(windows):
            strata.append(
                dict(
                    site_particle_id=sid,
                    window_ps=boundaries[i : i + 2],
                    duration_s=(boundaries[i + 1] - boundaries[i]) * 1e-12,
                    **_summary(
                        samples,
                        groups,
                        independent,
                        cfg.products,
                        (boundaries[i + 1] - boundaries[i]) * 1e-12,
                        covariance=exp.paired_covariance,
                        selectivity=selectivity,
                    ),
                )
            )
    rates = [
        {k: v for k, v in rate.items() if not k.endswith("_flux_per_site_s")}
        for rate in out["rates"]
    ]
    for rate in rates:
        rate["unit_activity_forward_time_s"] = 1 / rate["forward_s_inv"]
        rate["horizon_over_forward_time"] = net.time_s * rate["forward_s_inv"]
        rate["max_frame_spacing_over_forward_time"] = (
            max(c["max_frame_spacing_s"] for c in clocks) * rate["forward_s_inv"]
        )
        rate["max_effective_spacing_over_forward_time"] = {
            label: max(
                (
                    c["correlation"][label]["effective_spacing_s"] * rate["forward_s_inv"]
                    for c in clocks
                    if "effective_spacing_s" in c["correlation"][label]
                ),
                default=None,
            )
            for label in ("C", "N", "joint")
        }
    return dict(
        kind="prediction",
        type="time_resolved_local_exposure",
        strata=strata,
        md_source=source,
        local_activity=cfg.model_dump(),
        rates=rates,
        clocks=clocks,
        weighting="equal_group_then_equal_replica",
        temporal_weighting="elapsed_time_left_hold",
        solver_integrations=integrations,
        time_s=net.time_s,
        selectivity_basis="window_integrated_net_product",
        steady_state_claim=False,
    )
