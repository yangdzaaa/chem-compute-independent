"""Validate time-aligned MD observations supplied to the campaign."""

import math

import numpy as np
from pydantic import Field

from .kinetic_handoff import Input, Name
from .task_evidence import source_issue


class MDClockOffset(Input):
    seed: int = Field(gt=0)
    native_minus_common_ps: float = Field(allow_inf_nan=False)
    evidence: Name


def native_boundaries(boundaries, seeds, offsets):
    if len(seeds) != len(set(seeds)):
        raise ValueError("MD_replica_seeds_must_be_unique")
    by_seed = {row.seed: row.native_minus_common_ps for row in offsets}
    if offsets and (by_seed.keys() != set(seeds) or len(by_seed) != len(offsets)):
        raise ValueError("MD_clock_offsets_must_cover_each_replica_once")
    common = np.asarray(boundaries, dtype=float)
    if common.ndim != 1 or not np.all(np.isfinite(common)) or not np.all(np.diff(common) > 0):
        raise ValueError("MD_common_time_boundaries_must_be_finite_and_strictly_increasing")
    native = [[value + by_seed.get(seed, 0.0) for value in common] for seed in seeds]
    if any(not np.all(np.isfinite(values)) or not np.all(np.diff(values) > 0) for values in native):
        raise ValueError("MD_native_time_boundaries_must_be_finite_and_strictly_increasing")
    for window in native:
        check_window_duration(common, window)
    return native


def check_window_duration(common, native):
    # A clock offset may change the origin. A coarse time coordinate must not
    # stretch or compress a bin when that origin is translated or snapped.
    if not np.allclose(np.diff(common), np.diff(native), atol=0.0, rtol=1e-9):
        raise ValueError("MD_native_clock_cannot_resolve_common_window_duration")


def snap_time_boundaries(times, boundaries):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError("MD_replica_time_axis_must_be_finite_and_strictly_increasing")
    result = []
    for value in boundaries:
        if not math.isfinite(value):
            raise ValueError("MD_window_boundaries_must_be_finite")
        index = times.searchsorted(value)
        neighbours = times[max(index - 1, 0) : min(index + 1, len(times))]
        nearest = float(min(neighbours, key=lambda sample: abs(sample - value)))
        # Translated boundaries may land within a few representable values of a sample.
        result.append(nearest if abs(nearest - value) <= 2 * math.ulp(nearest) else value)
    return result


class MDReplicaPair(Input):
    reference_seeds: list[int] = Field(min_length=1, max_length=64)
    comparison_seeds: list[int] = Field(min_length=1, max_length=64)


class MDReplicaPairing(Input):
    independent_pairs_ref: Name
    pairs: list[MDReplicaPair] = Field(min_length=3, max_length=64)


def matching_values(supplied, expected, reason):
    if np.shape(supplied) != np.shape(expected) or not np.allclose(
        supplied, expected, atol=1e-12, rtol=1e-8
    ):
        raise ValueError(reason)


def residence_entries(times, boundaries, occupied, *, observed_at_start=False):
    counts = np.zeros((len(boundaries) - 1, 3, occupied.shape[1]))
    summaries = []
    for layer, flags in enumerate(occupied.T):
        change = np.diff(flags.astype(int), prepend=0, append=0)
        starts, stops = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
        observed = (starts > 0) | observed_at_start
        complete = observed & (stops < len(times))
        censored = observed & (stops == len(times))
        durations = times[stops[complete]] - times[starts[complete]]
        blocks = np.searchsorted(boundaries[1:-1], times[starts[complete]], side="right")
        np.add.at(counts[:, 0, layer], blocks, 1)
        np.add.at(counts[:, 2, layer], blocks, durations)
        blocks = np.searchsorted(boundaries[1:-1], times[starts[censored]], side="right")
        np.add.at(counts[:, 1, layer], blocks, 1)
        summaries.append(
            dict(
                complete_events=int(complete.sum()),
                left_censored=bool(flags[0] and not observed_at_start),
                right_censored=bool(flags[-1]),
                mean_complete_residence_ps=float(durations.mean()) if len(durations) else None,
            )
        )
    return counts, summaries


def block_evidence(elapsed, boundaries, bins, *, geometry=None, moments=None, entries=None):
    rows = elapsed.get("blocks")
    if not isinstance(rows, list) or len(rows) != len(boundaries) - 1:
        raise ValueError("elapsed_block_count_mismatch")
    fields = (
        "C_mean_count",
        "N_mean_count",
        "mean_volume_nm3",
        "joint_occupied_time_fraction",
        "CN_covariance_mol_L2",
        "joint_residence_completed_entries",
        "joint_residence_censored_entries",
        "joint_residence_completed_duration_ps",
    )
    for i, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or [row.get("start_ps"), row.get("end_ps")] != boundaries[i : i + 2].tolist()
        ):
            raise ValueError("elapsed_block_window_mismatch")
        for name in fields:
            values = row[name]
            if (
                not isinstance(values, list)
                or len(values) != bins
                or any(
                    type(value) not in (float, int) or not math.isfinite(value) for value in values
                )
                or (name.endswith("_entries") and any(type(value) is not int for value in values))
                or (name != "CN_covariance_mol_L2" and min(values) < 0)
                or (name == "mean_volume_nm3" and min(values) <= 0)
                or (name == "joint_occupied_time_fraction" and max(values) > 1 + 1e-12)
            ):
                raise ValueError(f"invalid_elapsed_block_field:{name}")
        if moments is not None:
            carbon, nitrogen, product, occupied = moments[i]
            expected = (*geometry[i], occupied, product - carbon * nitrogen, *entries[i])
            for name, value in zip(fields, expected, strict=True):
                matching_values(row[name], value, f"elapsed_block_recomputation_mismatch:{name}")
    matching_values(
        np.mean([row["joint_occupied_time_fraction"] for row in rows], axis=0),
        elapsed["joint_occupied_time_fraction"],
        "elapsed_block_occupancy_summary_mismatch",
    )
    for layer, residence in enumerate(elapsed["joint_residence"]):
        completed = sum(row["joint_residence_completed_entries"][layer] for row in rows)
        right_entries = sum(row["joint_residence_censored_entries"][layer] for row in rows)
        duration_sum = math.fsum(
            row["joint_residence_completed_duration_ps"][layer] for row in rows
        )
        complete_mean = residence["mean_complete_residence_ps"]
        if (
            completed != residence["complete_events"]
            or right_entries > int(residence["right_censored"])
            or (
                completed
                and (
                    complete_mean is None
                    or not math.isclose(duration_sum / completed, complete_mean, abs_tol=1e-12)
                )
            )
            or (not completed and (duration_sum or complete_mean is not None))
        ):
            raise ValueError("elapsed_block_residence_summary_mismatch")
    return rows


def charge_evidence(profile, elapsed, edges, mapping, observation):
    rows = elapsed["blocks"]
    keys = {"charge_density_e_nm3", "cumulative_charge_e_nm2", "mean_charge_in_range_e"}
    if profile is None:
        if (
            mapping is not None
            or "charge_source_ref" in elapsed
            or any(keys & row.keys() for row in rows)
        ):
            raise ValueError("elapsed_charge_profile_missing")
        return dict(status="missing")
    source = profile.get("source_ref")
    summary = profile.get("elapsed")
    expected_normal = "a cross b, relative to the selected compact surface"
    if (
        not isinstance(source, str)
        or not source.strip()
        or source != elapsed.get("charge_source_ref")
        or not isinstance(summary, dict)
        or any(
            row.get("source_ref") != source
            or row.get("integration_edges_nm") != edges
            or row.get("normal_definition") != expected_normal
            for row in (profile, summary)
        )
        or (mapping is not None and mapping.source_ref != source)
    ):
        raise ValueError("elapsed_charge_source_edges_or_normal_mismatch")
    values = []
    for row in rows:
        if not keys <= row.keys():
            raise ValueError("elapsed_charge_block_missing")
        density = np.asarray(row["charge_density_e_nm3"], dtype=float)
        cumulative = np.asarray(row["cumulative_charge_e_nm2"], dtype=float)
        inside = row["mean_charge_in_range_e"]
        if (
            density.shape != (len(edges) - 1,)
            or cumulative.shape != (len(edges),)
            or not np.isfinite(density).all()
            or not np.isfinite(cumulative).all()
            or type(inside) not in (int, float)
            or not math.isfinite(inside)
        ):
            raise ValueError("invalid_elapsed_charge_block")
        matching_values(
            cumulative,
            np.r_[0, np.cumsum(density * np.diff(edges))],
            "elapsed_charge_integration_mismatch",
        )
        values.append((density, cumulative, inside))
    total = summary["net_cell_charge_e"]
    if type(total) not in (int, float) or not math.isfinite(total):
        raise ValueError("invalid_elapsed_charge_summary")
    if any(
        row.get("neutrality_tolerance_e") != 1e-6
        or row.get("cell_neutral") is not (abs(total) <= 1e-6)
        for row in (profile, summary)
    ):
        raise ValueError("elapsed_charge_neutrality_mismatch")
    inside = float(np.mean([row[2] for row in values]))
    for actual, expected in (
        (profile["net_cell_charge_e"], total),
        (summary["mean_charge_in_range_e"], inside),
        (summary["mean_charge_outside_range_e"], total - inside),
        (summary["density_e_nm3"], np.mean([row[0] for row in values], axis=0)),
        (summary["cumulative_e_nm2"], np.mean([row[1] for row in values], axis=0)),
    ):
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("invalid_elapsed_charge_summary")
        matching_values(actual, expected, "elapsed_charge_summary_mismatch")
    if mapping is not None:
        matching_values(total, math.fsum(mapping.charges_e), "charge_mapping_net_cell_mismatch")
    if observation is not None:
        density, cumulative, charge = observation.transpose(1, 0, 2)
        for i, (actual_density, actual_cumulative, actual_inside) in enumerate(values):
            matching_values(actual_density, density[i], "elapsed_charge_coordinate_mismatch")
            matching_values(
                actual_cumulative, np.r_[0, cumulative[i]], "elapsed_charge_coordinate_mismatch"
            )
            matching_values(actual_inside, charge[i].sum(), "elapsed_charge_coordinate_mismatch")
    return dict(
        status="recomputed" if observation is not None else "summary_consistent",
        source_ref=source,
        net_cell_charge_e=total,
        normal_definition=expected_normal,
        integration_edges_nm=edges,
    )


def inspect_md_layer(result, request):
    """Project one layer without altering recorded quantities or their verification."""
    if (
        not isinstance(request, dict)
        or request.keys() - {"seed", "layer_nm", "offset", "limit", "paired"}
        or type(request.get("paired", False)) is not bool
        or ("seed" in request and request["seed"] is not None and type(request["seed"]) is not int)
    ):
        raise ValueError("invalid_md_elapsed_projection")
    layer = request.get("layer_nm")
    if (
        not isinstance(layer, list)
        or len(layer) != 2
        or any(type(value) not in (float, int) or not math.isfinite(value) for value in layer)
    ):
        raise ValueError("md_elapsed_projection_requires_exact_layer")
    offset, limit = request.get("offset", 0), request.get("limit", 25)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("invalid_md_elapsed_projection_page")
    source = result.get("md_source") or {}
    matches = [row for row in source.get("joint_blocks", []) if row["seed"] == request.get("seed")]
    if "seed" not in request or len(matches) != 1:
        raise ValueError("md_elapsed_projection_requires_recorded_seed")
    replica = matches[0]
    profiles = source.get("replicas") or [source]
    identity = next(row for row in profiles if row.get("seed", replica["seed"]) == replica["seed"])
    edges = identity["edges_nm"]
    bins = [i for i in range(len(edges) - 1) if edges[i : i + 2] == layer]
    if len(bins) != 1:
        raise ValueError("md_elapsed_projection_requires_exact_layer")
    i = bins[0]
    elapsed = replica.get("elapsed")
    reply = dict(
        seed=replica["seed"],
        layer_nm=layer,
        profile_sha256=identity["profile_sha256"],
        source_sha256={
            name: digest
            for name, digest in source.get("input_sha256", {}).items()
            if name in {identity["topology"], *identity["paths"]}
        },
        coordinates_verified=replica["coordinates_verified"],
    )

    if elapsed is None:
        return dict(reply, status="missing_elapsed_evidence", rows=[], next_offset=None)
    rows = elapsed["blocks"]
    if offset > len(rows):
        raise ValueError("md_elapsed_projection_offset_out_of_range")
    selected = []
    for j, block in enumerate(rows[offset : offset + limit], offset):
        values = {
            name: block[name][i]
            for name in (
                "C_mean_count",
                "N_mean_count",
                "mean_volume_nm3",
                "joint_occupied_time_fraction",
                "CN_covariance_mol_L2",
                "joint_residence_completed_entries",
                "joint_residence_censored_entries",
                "joint_residence_completed_duration_ps",
            )
        }
        if elapsed["charge"]["status"] != "missing":
            values["charge_density_e_nm3"] = block["charge_density_e_nm3"][i]
            values["cumulative_charge_e_nm2"] = block["cumulative_charge_e_nm2"][i : i + 2]
        if elapsed["verification"] == "recomputed":
            values.update(
                C_mean_mol_L=block["C_mean_mol_L"][i], N_mean_mol_L=block["N_mean_mol_L"][i]
            )
        selected.append(dict(index=j, start_ps=block["start_ps"], end_ps=block["end_ps"], **values))
    condition = result.get("local_activity") or {}
    return dict(
        reply,
        status=elapsed["verification"],
        rows=selected,
        total=len(rows),
        next_offset=offset + len(selected) if offset + len(selected) < len(rows) else None,
        charge=elapsed["charge"],
        residence=replica["residence"][i] if replica["residence"] else None,
        paired_prediction={
            "uncertainty": result.get("uncertainty"),
            "local_activity": condition,
            "activities": result.get("reservoir_activities"),
            "product_flux_per_site_s": result.get("reservoir_production_per_site_s"),
            "selectivity": result.get("selectivity"),
        }
        if request.get("paired") and condition.get("bin_nm") == layer
        else None,
    )


def compare_md_conditions(item, results, items):
    """Compare two sourced condition predictions at one declared time window."""
    spec = item["md_condition_comparison"]
    if (
        not isinstance(spec, dict)
        or not {"reference", "comparison"} <= spec.keys()
        or spec.keys() - {"reference", "comparison", "pairing"}
        or item["task_family"] != "microkinetics"
        or source_issue(item)
        or item["handoff"] != {"model": "open"}
        or not item.get("system_ref")
    ):
        raise ValueError("MD_comparison_requires_two_declared_passing_conditions_and_system")
    roles = ("reference", "comparison")
    ids = [spec[name] for name in roles]
    if (
        not all(isinstance(key, str) for key in ids)
        or len(set(ids)) != 2
        or set(ids) != set(item.get("depends_on", []))
        or any(items[key].get("system_ref") != item["system_ref"] for key in ids)
    ):
        raise ValueError("MD_comparison_requires_two_declared_passing_conditions_and_system")
    outputs = [results[spec[name]]["required_followups"][0] for name in roles]
    contexts, descriptions, charge_signatures = [], {}, []
    trajectories = {}
    from .open_kinetics import resolved_open_network

    for role, prediction in zip(roles, outputs, strict=True):
        source = prediction.get("md_source") or {}
        local = prediction.get("local_activity") or {}
        exposure = prediction.get("joint_exposure_observation") or {}
        window = (local.get("support_window") or {}).get("time_ps")
        if (
            prediction.get("type") != "open_mass_action"
            or not window
            or not source.get("input_identity_checked")
            or not exposure.get("replicas")
            or not all(
                row["coordinates_verified"] and row["elapsed_evidence"].get("window_ps") == window
                for row in exposure["replicas"]
            )
        ):
            raise ValueError("MD_comparison_requires_verified_common_window_predictions")
        network = resolved_open_network(prediction)
        for marker in local["markers"].values():
            network["species"][marker].pop("activity")
        contexts.append(
            (
                network,
                {
                    key: local[key]
                    for key in (
                        "model",
                        "activity_coefficients",
                        "standard_mol_L",
                        "identity_ref",
                        "reference_state",
                        "bin_nm",
                        "markers",
                        "products",
                        "verify_marker_molecules",
                    )
                },
                window,
            )
        )
        replicas = source.get("replicas") or [source]
        observations = exposure["replicas"]
        charge_rows = [
            (
                replica.get("charge_mapping"),
                replica["particle_ids"],
                observed["elapsed_evidence"]["charge"],
            )
            for replica, observed in zip(replicas, observations, strict=True)
        ]
        charge_signatures.append(
            {
                (mapping["source_ref"], tuple(sorted(zip(ids, mapping["charges_e"], strict=True))))
                for mapping, ids, charge in charge_rows
                if mapping is not None and charge["status"] == "recomputed"
            }
            if all(
                mapping is not None and charge["status"] == "recomputed"
                for mapping, _, charge in charge_rows
            )
            else set()
        )
        trajectory_windows = [
            dict(
                seed=observed["seed"],
                profile_sha256=replica["profile_sha256"],
                trajectory_sha256={path: source["input_sha256"][path] for path in replica["paths"]},
                window_ps=observed["elapsed_evidence"]["native_window_ps"],
            )
            for replica, observed in zip(replicas, observations, strict=True)
        ]
        trajectories[role] = {
            digest for row in trajectory_windows for digest in row["trajectory_sha256"].values()
        }
        descriptions[role] = dict(
            task_id=spec[role],
            source_sha256=source["input_sha256"],
            native_trajectory_windows=trajectory_windows,
            occupied_fraction=exposure["occupied_fraction"],
            conditional_concentration_mol_L=exposure["conditional_concentration_mol_L"],
            activities={
                key: prediction["reservoir_activities"][key] for key in local["markers"].values()
            },
            production_per_site_s={
                key: prediction["reservoir_production_per_site_s"][key] for key in local["products"]
            },
            selectivity=prediction["selectivity"],
            sampling_uncertainty=prediction["uncertainty"],
        )
    if contexts[0] != contexts[1]:
        raise ValueError("MD_comparison_window_activity_model_or_network_mismatch")
    before, after = (descriptions[name] for name in roles)
    if trajectories["reference"] == trajectories["comparison"]:
        raise ValueError("MD_comparison_requires_distinct_source_evidence")
    uncertainty = dict(
        status="joint_covariance_unavailable",
        covariance=None,
        shared_trajectory_digests=sorted(trajectories["reference"] & trajectories["comparison"]),
    )
    if "pairing" in spec:
        charge_status = (
            "charge_evidence_unavailable"
            if not all(charge_signatures)
            else "matching_charge_mapping"
            if charge_signatures[0] == charge_signatures[1] and len(charge_signatures[0]) == 1
            else "incompatible_charge_mappings"
        )
        uncertainty.update(
            _paired_md_difference(
                spec["pairing"],
                before,
                after,
                include_charge=charge_status == "matching_charge_mapping",
            ),
            charge_comparability=charge_status,
        )
    return dict(
        kind="prediction",
        type="MD_condition_comparison",
        system_ref=item["system_ref"],
        window_ps=contexts[0][-1],
        conditions=descriptions,
        difference={
            key: {name: after[key][name] - value for name, value in before[key].items()}
            if before[key] is not None and after[key] is not None
            else None
            for key in ("activities", "production_per_site_s", "selectivity")
        },
        difference_uncertainty=uncertainty,
    )


def _paired_md_difference(pairing, before, after, *, include_charge):
    """Join explicit replica groups and apply the paired delete-one covariance."""
    plan = MDReplicaPairing.model_validate(pairing)
    sides = (before, after)
    partitions = [
        [tuple(sorted(getattr(pair, field))) for pair in plan.pairs]
        for field in ("reference_seeds", "comparison_seeds")
    ]
    digest_pair = {}
    for side, groups in zip(sides, partitions, strict=True):
        rows = {r["seed"]: r for r in side["native_trajectory_windows"]}
        if sorted(seed for group in groups for seed in group) != sorted(rows):
            raise ValueError("paired_MD_requires_complete_unique_seed_partition")
        for i, group in enumerate(groups):
            for seed in group:
                for digest in rows[seed]["trajectory_sha256"].values():
                    if digest_pair.setdefault(digest, i) != i:
                        raise ValueError("paired_MD_reuses_trajectory_across_independent_pairs")
    replays = [side["sampling_uncertainty"].get("paired_leave_one_out") for side in sides]
    if any(row is None for row in replays):
        return dict(status="paired_MD_leave_one_out_unavailable")
    fields = [
        field
        for field in replays[0]["fields"]
        if field in replays[1]["fields"] and (include_charge or field != "charge_density_e_nm3")
    ]
    matrices = []
    for row, groups in zip(replays, partitions, strict=True):
        positions = {tuple(sorted(seeds)): i for i, seeds in enumerate(row["omitted_seeds"])}
        if positions.keys() != set(groups):
            raise ValueError("paired_MD_plan_must_match_retained_independent_groups")
        matrices.append(
            np.asarray(row["estimates"])[
                np.ix_(
                    [positions[group] for group in groups], [row["fields"].index(f) for f in fields]
                )
            ]
        )
    left, right = matrices
    difference = right - left
    n = len(plan.pairs)
    cross = (left - left.mean(0)).T @ (right - right.mean(0)) * ((n - 1) / n)
    return dict(
        status="paired_delete_one_trajectory_pair",
        independent_pairs_ref=plan.independent_pairs_ref,
        pair_count=n,
        fields=fields,
        covariance=(np.cov(difference.T, ddof=0) * (n - 1)).tolist(),
        reference_comparison_cross_covariance=cross.tolist(),
        scope="sampling_given_fixed_activity_and_kinetic_models",
    )
