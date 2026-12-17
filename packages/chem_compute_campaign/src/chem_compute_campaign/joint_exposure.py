"""Time-aligned local exposures and conditional surface kinetics."""

import math
from itertools import pairwise
from typing import Literal

import numpy as np
from ase.geometry import find_mic
from pydantic import Field

from .bridge_md_elapsed import (
    MDClockOffset,
    check_window_duration,
    native_boundaries,
    residence_entries,
    snap_time_boundaries,
)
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
    clock_offsets: list[MDClockOffset] = Field(default_factory=list, max_length=64)
    paired_covariance: bool = False
    retain_window_observations: bool = False


def inspect_exposure(result, request):
    """Read one recorded site/window with an optional projection of paired fields."""
    if (
        not isinstance(request, dict)
        or request.keys() - {"site_particle_id", "window_ps", "paired_fields"}
        or type(request.get("site_particle_id")) is not int
        or not isinstance(window := request.get("window_ps"), list)
        or len(window) != 2
        or any(type(value) not in (float, int) or not math.isfinite(value) for value in window)
        or not window[0] < window[1]
    ):
        raise ValueError("local_exposure_inspection_requires_exact_site_and_window")
    fields = request.get("paired_fields", [])
    if (
        not isinstance(fields, list)
        or len(fields) > 16
        or any(not isinstance(name, str) or not name for name in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("local_exposure_inspection_requires_unique_paired_fields")
    if result.get("type") != "time_resolved_local_exposure":
        return dict(status="missing_local_exposure")
    site = request["site_particle_id"]
    rows = [
        row
        for row in result["strata"]
        if row["site_particle_id"] == site and row["window_ps"] == window
    ]
    if len(rows) != 1:
        raise ValueError("local_exposure_inspection_requires_exact_site_and_window")
    row = dict(rows[0])
    paired = row.pop("paired_window_uncertainty", None)
    if fields:
        if paired is None or paired["covariance"] is None:
            row["paired_window_uncertainty"] = paired or dict(
                status="not_requested", covariance=None
            )
        else:
            order = paired["fields"]
            if not set(fields) <= set(order):
                raise ValueError("local_exposure_inspection_unknown_paired_field")
            indices = [order.index(name) for name in fields]
            matrix = paired["covariance"]
            row["paired_window_uncertainty"] = dict(
                status=paired["status"],
                fields=fields,
                covariance=[[matrix[i][j] for j in indices] for i in indices],
            )
    source = result["md_source"]
    return dict(
        status="recorded",
        **row,
        source_profiles=[
            dict(seed=replica.get("seed"), profile_sha256=replica["profile_sha256"])
            for replica in (source.get("replicas") or [source])
        ],
        sampling_ref=result["local_activity"]["exposure"]["sampling_ref"],
    )


def _local(md, frame, site, cfg, charges):
    cell = np.asarray(frame.cell())
    a, b, c = cell
    normal = np.cross(a, b)
    area = np.linalg.norm(normal)
    normal /= area
    radius = cfg.exposure.radius_nm
    if 2 * radius >= area / max(np.linalg.norm(a), np.linalg.norm(b)):
        raise ValueError("site_cylinder_self_overlap")
    xyz = np.asarray(frame.xyz_nm)
    markers = md.carbon + md.nitrogen
    relative = (xyz[markers] if charges is None else xyz) - xyz[site]
    relative -= np.rint(relative @ normal / (c @ normal))[:, None] * c
    z = relative @ normal
    _, distance = find_mic(relative - z[:, None] * normal, cell, pbc=[True, True, False])
    low, high = cfg.bin_nm
    inside = (
        (distance < radius)
        & (z >= low)
        & ((z <= high) if high == md.result.edges_nm[-1] else (z < high))
    )
    volume = math.pi * radius**2 * (high - low)
    charge_density = None
    if charges is not None:
        charge_density = math.fsum(charges[inside]) / volume
        inside = inside[markers]
    n = len(md.carbon)
    return np.array([inside[:n].sum(), inside[n:].sum()]) / (volume * 0.602214076), charge_density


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
    if "observation" in next(iter(samples.values())):
        result["replica_observations"] = [
            dict(seed=seed, **row["observation"]) for seed, row in samples.items()
        ]
    film = next(iter(samples.values())).get("film")
    if film:
        result["film_boundary"] = {
            name: {
                key: float(
                    np.mean(
                        [
                            np.mean([samples[seed]["film"][name][key] for seed in group])
                            for group in groups
                        ]
                    )
                )
                for key in fields
            }
            for name, fields in film.items()
        }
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
            if all(row.get("charge_density") is not None for row in samples.values()):
                charge = averages("charge_density")
                fields.append("charge_density_e_nm3")
                omitted = np.column_stack((omitted, (charge.sum() - charge) / (n - 1)))
            if film:
                matrix = np.asarray(
                    [
                        np.mean(
                            [
                                [samples[seed]["film"][name]["end_activity"] for name in film]
                                for seed in group
                            ],
                            axis=0,
                        )
                        for group in groups
                    ]
                )
                fields.extend(f"film_end_activity:{name}" for name in film)
                omitted = np.column_stack((omitted, (matrix.sum(0) - matrix) / (n - 1)))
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
    if not np.all(np.diff(boundaries) > 0):
        raise ValueError("local_exposure_native_boundaries_not_strictly_increasing")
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
        windows.append((slice(int(start - first), int(stop - first)), spans * 1e-12))
    return first, last, windows


def _constant_activity_spans(activities, durations):
    starts = np.r_[0, np.flatnonzero(np.any(activities[1:] != activities[:-1], axis=1)) + 1]
    return activities[starts], np.add.reduceat(durations, starts)


def _residence(times, bounds, occupied, *, preceding_occupied, endpoint_occupied):
    start, end = bounds
    grid = np.r_[start, times[1:], end]
    # A sample at end can close an episode. An entry at end belongs to the next window.
    flags = np.r_[occupied, occupied[-1] and endpoint_occupied is not False][:, None]
    entries, summaries = residence_entries(
        grid, bounds, flags, observed_at_start=preceding_occupied is False
    )
    return dict(
        summaries[0],
        observed_entries=int(entries[0, :2, 0].sum()),
        right_censored_entries=int(entries[0, 1, 0]),
        boundary_basis="left_hold",
    )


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
    native_windows = native_boundaries(boundaries, seeds, exp.clock_offsets)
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
        for md, native in zip(runs, native_windows, strict=True):
            r = md.result
            if not r.snapshots:
                raise ValueError("local_exposure_requires_aligned_coordinates")
            times_ps = np.asarray(r.time_ps)
            if exp.clock_offsets:
                requested = native
                native = snap_time_boundaries(times_ps, native)
                check_window_duration(requested, native)
            first, last, intervals = _window_intervals(times_ps, native, exp.max_sample_gap_ps)
            charges = (
                np.asarray(md.charge_mapping.charges_e)
                if exp.retain_window_observations and md.charge_mapping is not None
                else None
            )
            # Include the adjacent samples for classifying entries and exits on window boundaries.
            offset = max(first - 1, 0) if exp.retain_window_observations else first
            stop = last + int(exp.retain_window_observations)
            all_values, all_charge = zip(
                *(_local(md, f, index, cfg, charges) for f in r.snapshots[offset:stop]), strict=True
            )
            trace = np.asarray(all_values[first - offset : last - offset])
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
                film = req["film_boundary"] or {}
                film_window = {
                    name: dict(
                        initial_activity=row["initial_activity"],
                        end_activity=row["initial_activity"],
                        integrated_bulk_influx_per_site=0.0,
                        integrated_reaction_exchange_per_site=0.0,
                        inventory_balance_error_per_site=0.0,
                    )
                    for name, row in film.items()
                }
                for pair, h in zip(merged_activities, spans, strict=True):
                    for label, activity in zip(("C", "N"), pair, strict=True):
                        req["species"][cfg.markers[label]]["activity"] = float(activity)
                    req["time_s"] = float(h)
                    out = solve(req, integrate_flux=True)
                    req["initial"] = out["coverage"]
                    for name, window in film_window.items():
                        layer = out["film_boundary"][name]
                        film[name]["initial_activity"] = window["end_activity"] = layer["activity"]
                        window["integrated_bulk_influx_per_site"] += layer[
                            "integrated_bulk_influx_per_site"
                        ]
                        window["integrated_reaction_exchange_per_site"] += out["yield_per_site"][
                            name
                        ]
                        window["inventory_balance_error_per_site"] += layer[
                            "inventory_balance_error_per_site"
                        ]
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
                    **({"film": film_window} if film_window else {}),
                )
                if exp.retain_window_observations:
                    lo, hi = native[w : w + 2]
                    begin, end = first + interval.start, first + interval.stop
                    preceding = None
                    if (
                        begin > offset
                        and times_ps[begin] == lo
                        and exp.max_sample_gap_ps is not None
                        and lo - times_ps[begin - 1] <= exp.max_sample_gap_ps
                    ):
                        preceding = bool((all_values[begin - 1 - offset] > 0).all())
                    charge_density = (
                        float(np.average(all_charge[begin - offset : end - offset], weights=times))
                        if charges is not None
                        else None
                    )
                    windows[w][r.seed].update(
                        charge_density=charge_density,
                        observation=dict(
                            native_window_ps=[lo, hi],
                            observed_intervals=end - begin,
                            charge_density_e_nm3=charge_density,
                            charge_source_ref=md.charge_mapping.source_ref
                            if charges is not None
                            else None,
                            residence=_residence(
                                times_ps[begin:end],
                                [lo, hi],
                                cooccupied[interval],
                                preceding_occupied=preceding,
                                endpoint_occupied=bool((all_values[end - offset] > 0).all())
                                if times_ps[end] == hi
                                else None,
                            ),
                        ),
                    )
            clocks.append(
                dict(
                    site_particle_id=sid,
                    seed=r.seed,
                    frame_spacing_s=float(dt.mean()),
                    max_frame_spacing_s=float(dt.max()),
                    correlation=diag,
                    **({"native_boundaries_ps": native} if exp.clock_offsets else {}),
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
