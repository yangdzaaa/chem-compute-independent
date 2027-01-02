"""Stratified AIMD frame export and geometry-bound DFT label handoff."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from bisect import bisect_left, insort
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.geometry import find_mic
from ase.io import write
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .aimd_models import EXPORT_SCHEMA, SamplingOptions, SelectionOptions
from .aimd_sampling import _analyze, _energy_bases, frame_observables
from .aimd_sampling_events import (
    attach_interface_witnesses,
    collect_interface_events,
    collect_pair_events,
    event_at,
    pair_geometry,
    time_in_window,
)
from .aimd_sampling_interface import InterfaceAnalysis, _distances, _indices
from .aimd_selection_cache import (
    SELECTION_PAGE_SCHEMA,
    SelectionCacheError,
    read_selection_page,
    write_selection_pages,
)
from .aimd_trajectory import (
    _json,
    cp2k_optimization_evidence,
    read_aimd_frame,
    trajectory_metadata,
    trajectory_snapshot,
)


def _local_features(geometry, pbc, symbols, centers, neighbors, cutoff, central_species):
    keys = set()
    nearest = defaultdict(list)
    positions = np.asarray(geometry["positions_angstrom"])
    for center, distances in _distances(
        positions, geometry["cell_angstrom"], pbc, centers, neighbors
    ):
        matched = neighbors[(neighbors != center) & (distances <= cutoff)]
        keys.add((symbols[center], tuple(sorted(Counter(symbols[i] for i in matched).items()))))
        if central_species:
            nearest[symbols[center]].append(
                float(np.min(distances[neighbors != center], initial=cutoff))
            )
    return keys, [float(np.mean(nearest[symbol])) for symbol in central_species]


def _feedback_state(connection, metadata, feedback):
    if feedback is None:
        return None
    selection, training, split, retry_steps = feedback
    segments = metadata["segments"]
    verify_aimd_event_evidence(selection, segments)
    mother = segments[0]["source"].get("trajectory_id") if segments else None
    if not mother or selection.get("trajectory_id") != mother:
        raise ValueError("feedback requires the same explicit mother trajectory ID")
    lineage = training.get("mlp_lineage")
    if (
        not isinstance(lineage, dict)
        or training.get("feedback_trajectory_id") != mother
        or training.get("feedback_split") != split
        or lineage["trajectory_splits"].get(mother, split) != split
        or any(
            lineage.get("trajectory_artifact_splits", {}).get(digest, split) != split
            for digest in _trajectory_artifacts(segments)
        )
        or any(
            lineage.get("trajectory_task_splits", {}).get(task, split) != split
            for task in _trajectory_tasks(segments)
        )
    ):
        raise ValueError(
            "feedback split disagrees with the mother trajectory in the training manifest"
        )
    accepted = set(lineage["trajectory_steps"].get(mother, ()))
    history = {int(step): digest for step, digest in selection["proposal_geometry_by_step"].items()}
    proposal_sources = selection.get("proposal_source_by_step", {})
    accepted_sources = lineage.get("trajectory_frame_ids", {}).get(mother, {})
    retries = set(retry_steps)
    if len(retries) != len(retry_steps) or not retries <= history.keys() or retries & accepted:
        raise ValueError("retry_steps must be unique previous proposals without accepted labels")
    if len(accepted | history.keys()) > 10000:
        raise ValueError("feedback exceeds the trajectory history window")
    current_proposals = {item["step"]: item["frame_id"] for item in selection.get("frames", [])}
    rejection_by_id = {item["frame_id"]: item["reason"] for item in training.get("rejected", [])}
    missing = set(training.get("missing_frame_ids", []))
    withdrawn = lineage.get("retracted_label_tasks", {})
    retry_evidence = []
    for step in sorted(retries):
        frame_id = current_proposals.get(step) or proposal_sources.get(str(step))
        if frame_id in rejection_by_id:
            retry_evidence.append(
                dict(
                    step=step,
                    frame_id=frame_id,
                    status="rejected",
                    reason=rejection_by_id[frame_id],
                )
            )
        elif frame_id in withdrawn:
            retry_evidence.append(
                dict(
                    step=step,
                    frame_id=frame_id,
                    status="retracted",
                    previous_tasks=withdrawn[frame_id],
                )
            )
        elif frame_id in missing:
            retry_evidence.append(dict(step=step, frame_id=frame_id, status="missing_label"))
        else:
            retry_evidence.append(dict(step=step, frame_id=frame_id, status="unknown"))
    unavailable = []
    anchors = []
    for step in sorted(accepted | retries):
        if connection.execute("SELECT 1 FROM frames WHERE step=?", (step,)).fetchone() is None:
            unavailable.append(step)
            continue
        frame = read_aimd_frame(connection, step)
        identity = selection_frame_identity(frame)
        if step in history and identity["geometry_sha256"] != history[step]:
            raise ValueError(f"feedback frame geometry disagrees at step {step}")
        pinned = (
            accepted_sources.get(str(step)) if step in accepted else proposal_sources.get(str(step))
        )
        if pinned is not None and pinned != identity["frame_id"]:
            raise ValueError(f"feedback frame source changed at step {step}")
        if step in accepted:
            geometry_split = lineage["geometry_splits"].get(identity["geometry_sha256"])
            if geometry_split != split:
                raise ValueError(f"feedback label geometry or split disagrees at step {step}")
            anchors.append(step)
    return dict(
        split=split,
        history=history,
        proposal_sources=proposal_sources,
        accepted=accepted,
        retries=retries,
        unavailable=unavailable,
        anchors=anchors,
        retry_evidence=retry_evidence,
    )


def _trajectory_artifacts(segments):
    return {segment["artifacts"]["path"]["sha256"] for segment in segments}


def _trajectory_tasks(segments):
    return {task for segment in segments if (task := segment["source"].get("task_ref"))}


def _selection(connection, metadata, request, feedback, event_page=None, prior_events=()):
    if request.retry_only and (feedback is None or not feedback["retries"]):
        raise ValueError("retry_only requires at least one explicit feedback retry step")
    varying = (
        request.observable == "volume_angstrom3"
        or request.interface is not None
        or request.local_environment is not None
        or request.pair_event is not None
        or request.interface_event is not None
    )
    fields = (
        "step, time_fs, segment, native_step, source_frame, gap_before, thermo, scf, "
        "forces IS NOT NULL AS has_forces"
    )
    if varying:
        fields += ", structure"
    query = f"SELECT {fields} FROM frames WHERE step BETWEEN ? AND ? ORDER BY step"
    event = request.pair_event or request.interface_event
    cohort_sampling = request.include_event_background or request.stratify_event_phase
    if request.pair_event:
        events = collect_pair_events(
            connection.execute(query, request.sql_args()),
            event,
            metadata["symbols"],
            metadata["pbc"],
            request.converged_only,
        )
    elif request.interface_event:
        witnesses = request.interface_event_witnesses
        events, *observations = collect_interface_events(
            connection.execute(query, request.sql_args()),
            [event, *(witnesses.conditions if witnesses else ())],
            request.interface,
            metadata["symbols"],
            metadata["pbc"],
            request.converged_only,
        )
        if witnesses is not None:
            events = attach_interface_witnesses(events, observations, witnesses)
    else:
        events = []
    for item in events:
        item["event_observation_sha256"] = _event_observation(item, metadata["segments"])
    duplicate_events = {item["event_observation_sha256"] for item in events}.intersection(
        prior_events
    )
    eligible_events = (
        [item for item in events if item["event_observation_sha256"] not in duplicate_events]
        if duplicate_events
        else events
    )
    if event_page is not None:
        offset, limit = event_page
        return dict(
            status="ok",
            duplicate_event_observations=len(duplicate_events),
            event_page=dict(
                offset=offset,
                count=len(eligible_events),
                next_offset=offset + limit if offset + limit < len(eligible_events) else None,
                items=[
                    _event_window_reference(connection, request, item, event)
                    for item in eligible_events[offset : offset + limit]
                ],
            ),
        )
    event_times = [item["time_fs"] for item in eligible_events]
    duplicate_observations = (
        [item for item in events if item["event_observation_sha256"] in duplicate_events]
        if duplicate_events
        else []
    )
    duplicate_times = [item["time_fs"] for item in duplicate_observations]
    event_omission = (
        "outside_pair_event_window" if request.pair_event else "outside_interface_event_window"
    )
    event_block = 0
    sampling = None
    if request.minimum_spacing_fs is None:
        analysis = SamplingOptions(
            first_step=request.first_step,
            last_step=request.last_step,
            interface=request.interface,
            observable=request.observable,
            maximum_lag_frames=request.maximum_lag_frames,
            scf_policy="converged_only" if request.converged_only else "exclude_failed",
        )
        estimate = _analyze(
            metadata, analysis, connection.execute(query, request.sql_args()), varying
        )
        sampling = estimate["sampling"]
        if sampling["status"] != "conditional_estimate":
            return dict(
                status="blocked",
                reason="spacing_unknown_supply_minimum_spacing_fs",
                sampling=sampling,
            )
        spacing = sampling["recommended_spacing_fs"]
    else:
        spacing = request.minimum_spacing_fs
    interface = (
        InterfaceAnalysis(request.interface, metadata["symbols"], metadata["pbc"])
        if request.interface
        else None
    )
    proposals = defaultdict(list)
    potential, eligible, omitted = Counter(), Counter(), Counter()
    reservoir_population = Counter()
    rng = random.Random(request.seed)
    previous_times = {}
    environment = request.local_environment
    descriptor_species = []
    if environment:
        centers = _indices(environment.centers, metadata["symbols"])
        neighbors = _indices(environment.neighbors, metadata["symbols"])
        if request.minimum_environment_distance_angstrom is not None:
            descriptor_species = sorted({metadata["symbols"][i] for i in centers})
    anchor_times = []
    anchor_descriptors = []
    for step in feedback["anchors"] if feedback else ():
        frame = read_aimd_frame(connection, step)
        if frame["time_fs"] is not None:
            anchor_times.append(frame["time_fs"])
        if descriptor_species:
            _, descriptor = _local_features(
                frame,
                metadata["pbc"],
                metadata["symbols"],
                centers,
                neighbors,
                environment.cutoff_angstrom,
                descriptor_species,
            )
            anchor_descriptors.append(descriptor)
    anchor_times.sort()
    anchor_tree = None
    if anchor_descriptors:
        from scipy.spatial import cKDTree

        anchor_tree = cKDTree(anchor_descriptors)
    novelty = request.minimum_environment_distance_angstrom
    if novelty is not None:
        novelty *= np.sqrt(len(descriptor_species))
    retry_candidates = defaultdict(list)
    disagreement = feedback.get("disagreement", {}).get("scores", {}) if feedback else {}
    reset_interface = False
    energy_definition = None
    candidate_query, candidate_args = query, request.sql_args()
    if request.retry_only and event is None and interface is None:
        retries = sorted(feedback["retries"])
        placeholders = ",".join("?" for _ in retries)
        candidate_query = query.removesuffix("ORDER BY step") + (
            f"AND step IN ({placeholders}) ORDER BY step"
        )
        candidate_args = (*candidate_args, *retries)
    candidate_rows = 0
    for row in connection.execute(candidate_query, candidate_args):
        candidate_rows += 1
        time = row["time_fs"]
        step = row["step"]
        invalid_scf = row["scf"] not in {"unknown", "converged"} or (
            request.converged_only and row["scf"] != "converged"
        )
        if row["gap_before"] or time is None or invalid_scf:
            event_block += 1
        if invalid_scf:
            omitted["scf_not_verified"] += 1
            reset_interface = True
            continue
        if time is None:
            omitted["missing_time"] += 1
            reset_interface = True
            continue
        event_context = (
            event_at(
                eligible_events, event_times, time, event_block, event.before_fs, event.after_fs
            )
            if event
            else None
        )
        outside_event = event is not None and event_context is None
        cohort = ""
        if outside_event and request.include_event_background:
            cohort = "background"
        elif event_context is not None and cohort_sampling:
            cohort = "event"
            if request.stratify_event_phase:
                confirmed = event_context["time_fs"]
                started = (event_context.get("entry_source") or {}).get("time_fs", confirmed)
                cohort = (
                    "before" if time < started else "after" if time > confirmed else "observation"
                )
        exclude_background = outside_event and not request.include_event_background
        if exclude_background and interface is None:
            omitted[event_omission] += 1
            continue
        cell = None
        if varying:
            structure = json.loads(row["structure"])
            cell = structure["cell_angstrom"]
        thermo = json.loads(row["thermo"])
        values = frame_observables(thermo, float(np.linalg.det(cell)) if cell else None)
        if interface:
            values.update(
                interface.frame(
                    np.asarray(structure["positions_angstrom"]),
                    cell,
                    step,
                    time,
                    reset=bool(row["gap_before"]) or reset_interface,
                )
            )
        reset_interface = False
        if (
            event_context is None
            and duplicate_observations
            and event_at(
                duplicate_observations,
                duplicate_times,
                time,
                event_block,
                event.before_fs,
                event.after_fs,
            )
            is not None
        ):
            omitted["prior_event_observation"] += 1
            continue
        if exclude_background:
            omitted[event_omission] += 1
            continue
        retry = feedback is not None and step in feedback["retries"]
        if request.retry_only and not retry:
            continue
        if feedback and (
            step in feedback["accepted"] or (step in feedback["history"] and not retry)
        ):
            omitted["feedback_previously_sampled"] += 1
            continue
        anchor_index = bisect_left(anchor_times, time)
        if any(
            abs(time - anchor) + 1e-8 < spacing
            for anchor in anchor_times[max(anchor_index - 1, 0) : anchor_index + 1]
        ):
            omitted["feedback_spacing"] += 1
            continue
        value = values.get(request.observable)
        if value is None:
            omitted["missing_observable"] += 1
            continue
        if request.observable == "potential_ev":
            definition, _ = _energy_bases(thermo, values)
            if energy_definition not in (None, definition):
                raise ValueError(
                    "selection mixes energy definitions; narrow the window to one basis"
                )
            energy_definition = definition
        stratum = 0
        if request.edges:
            if not request.edges[0] <= value <= request.edges[-1]:
                omitted["out_of_range"] += 1
                continue
            stratum = min(
                int(np.searchsorted(request.edges, value, side="right")) - 1, len(request.edges) - 2
            )
        keys = [(stratum, "", (), cohort)]
        descriptor = None
        if environment:
            features, descriptor = _local_features(
                structure,
                metadata["pbc"],
                metadata["symbols"],
                centers,
                neighbors,
                environment.cutoff_angstrom,
                descriptor_species,
            )
            keys = [(stratum, *feature, cohort) for feature in sorted(features)]
        if anchor_tree is not None and anchor_tree.query(descriptor)[0] < novelty:
            omitted["feedback_environment_similarity"] += 1
            continue
        potential.update(keys)
        if len(potential) > 2048:
            raise ValueError("too_many_local_environment_strata_narrow_the_selection")
        if not (disagreement and retry):
            previous_time = previous_times.get(cohort)
            if previous_time is not None and time - previous_time + 1e-8 < spacing:
                omitted["spacing"] += 1
                continue
            previous_times[cohort] = time
        sample = dict(step=step, time_fs=time, stratum=stratum, observable_value=value)
        if retry and step in disagreement:
            sample["force_disagreement_ev_per_angstrom"] = disagreement[step]
        if cohort:
            sample["event_cohort"] = cohort
        if event_context is not None and request.pair_event:
            distance, image = pair_geometry(structure, event.atoms, metadata["pbc"])
            sample["pair_event"] = {
                **event_context,
                "selected_distance_angstrom": distance,
                "selected_second_atom_image_shift": image,
                "relative_time_fs": time - event_context["time_fs"],
            }
        elif event_context is not None:
            sample["interface_event"] = {
                **event_context,
                "selected_source": dict(
                    step=step, time_fs=time, segment=row["segment"], native_step=row["native_step"]
                ),
                "relative_time_fs": time - event_context["time_fs"],
            }
        if descriptor_species:
            sample["environment_descriptor_angstrom"] = descriptor
        for key in keys:
            eligible[key] += 1
            if retry:
                retry_candidates[key].append(sample)
                continue
            reservoir_population[key] += 1
            bucket = proposals[key]
            if len(bucket) < request.per_stratum:
                bucket.append(sample)
            elif (index := rng.randrange(reservoir_population[key])) < len(bucket):
                bucket[index] = sample
    strata = (
        sorted(potential)
        if environment or cohort_sampling
        else [(i, "", (), "") for i in range(max(1, len(request.edges) - 1))]
    )
    indices = {key: index for index, key in enumerate(strata)}
    for key, candidates in retry_candidates.items():
        if disagreement:
            candidates.sort(key=lambda row: (-disagreement.get(row["step"], -1), row["step"]))
        pool = candidates + proposals[key]
        proposals[key] = pool if disagreement else pool[: request.per_stratum]
    ranked = sorted(proposals, key=lambda key: (eligible[key], key))
    if cohort_sampling:
        cohort_rank = Counter()
        order = {}
        for key in ranked:
            cohort = key[3]
            order[key] = (cohort_rank[cohort], cohort == "background")
            cohort_rank[cohort] += 1
        ranked.sort(key=order.__getitem__)
    if disagreement:
        ranked.sort(key=lambda key: -disagreement.get(proposals[key][0]["step"], -1))
    picked = {}
    picked_times = []
    represented = Counter()
    rounds = max(map(len, proposals.values()), default=0) if disagreement else request.per_stratum
    for ordinal in range(rounds):
        for key in ranked:
            if represented[key] >= request.per_stratum or ordinal >= len(proposals[key]):
                continue
            sample = proposals[key][ordinal]
            step = sample["step"]
            if (
                step not in picked
                and request.max_frames is not None
                and len(picked) >= request.max_frames
            ):
                omitted["frame_budget"] += 1
                continue
            if step not in picked and novelty is not None:
                descriptor = np.asarray(sample["environment_descriptor_angstrom"])
                if any(
                    np.linalg.norm(descriptor - entry["environment_descriptor_angstrom"]) < novelty
                    for entry in picked.values()
                ):
                    omitted["environment_similarity"] += 1
                    continue
            if step not in picked and (cohort_sampling or disagreement):
                time = sample["time_fs"]
                index = bisect_left(picked_times, time)
                if any(
                    abs(time - prior) + 1e-8 < spacing
                    for prior in picked_times[max(index - 1, 0) : index + 1]
                ):
                    omitted["joint_retry_spacing" if disagreement else "cross_cohort_spacing"] += 1
                    continue
                insort(picked_times, time)
            entry = picked.setdefault(step, {**sample, "environment_strata": []})
            if environment:
                entry["environment_strata"].append(indices[key])
            represented[key] += 1
    selected = [picked[step] for step in sorted(picked)]
    return dict(
        status="ok" if selected else "empty",
        selection_basis=(
            "force_disagreement_retry_priority_with_joint_spacing"
            if disagreement
            else "event_phase_reservoirs_with_joint_spacing"
            if request.stratify_event_phase
            else "event_and_background_reservoirs_with_joint_spacing"
            if cohort_sampling
            else "global_chronological_spacing_then_seeded_uniform_reservoir_per_stratum"
        ),
        spacing_fs=spacing,
        spacing_basis="conditional_autocorrelation" if sampling else "caller_declared",
        candidate_rows_scanned=candidate_rows,
        sampling=sampling,
        selected=selected,
        pair_event_count=len(events) if request.pair_event is not None else None,
        interface_event_count=len(events) if request.interface_event is not None else None,
        duplicate_event_observations=len(duplicate_events),
        environment_descriptor_species=descriptor_species or None,
        omitted=dict(omitted),
        strata=[
            dict(
                index=i,
                edges=request.edges[key[0] : key[0] + 2] if request.edges else None,
                central_species=key[1] or None,
                neighbor_counts=dict(key[2]) if environment else None,
                **({"event_cohort": key[3]} if key[3] else {}),
                in_bin=potential[key],
                after_spacing=eligible[key],
                selected=represented[key],
            )
            for i, key in enumerate(strata)
        ],
    )


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _event_source_digest(segments):
    return _digest([(segment["source"], segment["artifacts"]) for segment in segments])


def verify_aimd_event_evidence(manifest, segments):
    pinned = manifest.get("event_source_sha256")
    if pinned is not None and pinned != _event_source_digest(segments):
        raise ValueError("selection event evidence changed; regenerate the selection")


def _event_observation(event, segments):
    source = event["confirmation_source"]
    segment = segments[source["segment"]]
    direction = event.get("direction")
    atoms = sorted(event["atom_indices"]) if direction else event["atom_indices"]
    return _digest(
        [
            segment["artifacts"]["path"]["sha256"],
            segment["source"]["format"],
            source["source_frame"],
            event.get("kind"),
            direction,
            atoms,
            event.get("pair_atoms"),
        ]
    )


def prior_event_observations(manifest):
    """Read selected event identities from a pinned, published AIMD bundle."""
    if not manifest.get("event_source_sha256"):
        raise ValueError("prior event selection must contain a bound trajectory event source")
    segments = manifest["source_segments"]
    verify_aimd_event_evidence(manifest, segments)
    observations = set()
    for frame in manifest["frames"]:
        event = frame.get("pair_event") or frame.get("interface_event")
        if event is None:
            continue
        if "event_observation_sha256" not in event or "confirmation_source" not in event:
            raise ValueError("prior event selection must contain verified observation identities")
        key = _event_observation(event, segments)
        if key != event.get("event_observation_sha256"):
            raise ValueError("prior event selection must contain verified observation identities")
        observations.add(key)
    if not observations:
        raise ValueError("prior event selection contains no representative event frames")
    return observations


def export_aimd_window(store, first, last, destination, *, check_source, max_atoms, max_bytes):
    """Publish a verified uniform window for the shared MD trajectory reader."""
    with trajectory_snapshot(store, check_source=check_source) as connection:
        metadata = trajectory_metadata(connection, extent=False)
        if not metadata["pbc"] or not all(metadata["pbc"]):
            raise ValueError("MD interface export requires three periodic axes")
        query = (
            "SELECT step,time_fs,gap_before,scf,segment,native_step,source_frame,structure "
            "FROM frames WHERE step BETWEEN ? AND ? ORDER BY step"
        )
        atoms, origins = [], []
        stride = None
        previous = None
        for row in connection.execute(query, (first, last)):
            step, time = row["step"], row["time_fs"]
            if time is None or row["scf"] not in {"converged", "unknown"}:
                raise ValueError(
                    "MD interface export requires usable SCF and physical time evidence"
                )
            if previous is not None:
                step_delta, dt = step - previous["step"], time - previous["time_fs"]
                if row["gap_before"] or dt <= 0 or 8 * math.ulp(time) > dt:
                    raise ValueError("MD interface window crosses a missing or unresolved frame")
                if stride is None:
                    stride = step_delta
                elif step_delta != stride:
                    raise ValueError("MD interface window requires uniform step and time intervals")
            if (len(atoms) + 1) * len(metadata["symbols"]) > max_atoms:
                raise ValueError("MD interface window exceeds the geometry budget")
            frame = json.loads(row["structure"])
            geometry = dict(
                symbols=metadata["symbols"],
                pbc=metadata["pbc"],
                cell_angstrom=frame["cell_angstrom"],
                positions_angstrom=frame["positions_angstrom"],
            )
            ref = {
                key: row[key]
                for key in ("step", "time_fs", "segment", "native_step", "source_frame", "scf")
            }
            atoms.append(_atoms(geometry, _digest(dict(geometry=geometry, origin=ref))))
            atoms[-1].info.update(aimd_step=step, aimd_time_fs=time)
            origins.append(ref)
            previous = row
        if len(atoms) < 2 or origins[0]["step"] != first or origins[-1]["step"] != last:
            raise ValueError("MD interface window requires both endpoints and at least two frames")
        # Carry the same decimal grid as the interface reader. Extrapolating
        # a binary first difference (e.g. 10.1 - 10) moves discard boundaries
        # and can turn a long uniform window into a spurious cadence change.
        origin = Fraction(str(origins[0]["time_fs"]))
        span = Fraction(str(origins[-1]["time_fs"])) - origin
        interval = float(span / (len(origins) - 1))
        first_ps = float(origin / 1000)
        for index, frame in enumerate(origins):
            expected = first_ps * 1000 + index * interval
            if abs(frame["time_fs"] - expected) > max(4 * math.ulp(expected), interval * 1e-5):
                raise ValueError("MD interface window requires uniform step and time intervals")
        path = str(destination / "window.extxyz")
        manifest = dict(
            schema_version="chem.compute.md.aimd-interface-window.v1",
            frames=origins,
            frame_count=len(origins),
            file_sha256={},
            source_segments=metadata["segments"],
            interface_inputs=dict(
                paths=[path],
                topology=path,
                aimd=dict(
                    frame_interval_fs=interval,
                    first_step=first,
                    step_interval=stride,
                    first_time_ps=first_ps,
                ),
            ),
        )
        result = _write_new_bundle(
            destination, [("window.extxyz", atoms)], manifest, max_bytes=max_bytes
        )
        published_hashes = {path: manifest["file_sha256"]["window.extxyz"]}
    return {
        key: value for key, value in manifest.items() if key not in {"frames", "source_segments"}
    } | {
        "manifest_path": result,
        "input_sha256": published_hashes,
        "sampling_weighting": "uniform_saved_frame_grid",
    }


def _write_new_bundle(destination: Path, files, manifest, *, max_bytes=None) -> str:
    """Stage all artifacts, then publish the manifest last. Readers use it as commit marker."""
    destination.mkdir()
    created = []
    total_bytes = 0
    try:
        for filename, payload in files:
            path = destination / filename
            with path.open("x") as handle:
                created.append(path)
                if isinstance(payload, bytes):
                    handle.buffer.write(payload)
                elif isinstance(payload, str):
                    handle.write(payload)
                elif filename.endswith(".vasp"):
                    write(handle, payload, format="vasp", sort=False)
                elif filename.endswith(".xyz"):
                    write(handle, payload, format="xyz")
                else:
                    if binding := manifest.get("mlp_bindings", {}).get(filename):
                        # Bind the training identity before computing the file digest.
                        # ASE's JSON comment reader can lose non-ASCII escape sequences.
                        payload.info["aimd_binding_sha256"] = _digest({
                            **{key: value.strip() for key, value in binding.items() if key != "source"},
                            "source": {
                                key: value.strip() if isinstance(value, str) else value
                                for key, value in binding["source"].items()
                            },
                        })
                    write(handle, payload, format="extxyz", write_results=True)
            with path.open("rb") as handle:
                manifest["file_sha256"][filename] = hashlib.file_digest(
                    handle, "sha256"
                ).hexdigest()
            total_bytes += path.stat().st_size
            if max_bytes is not None and total_bytes > max_bytes:
                raise ValueError("export_byte_budget_exceeded")
            if filename in manifest.get("mlp_bindings", {}):
                manifest["mlp_bindings"][filename]["source"]["source_sha256"] = manifest[
                    "file_sha256"
                ][filename]
        path = destination / "manifest.json"
        staged = destination / ".manifest.json"
        with staged.open("x") as handle:
            created.append(staged)
            handle.write(_json(manifest) + "\n")
        if max_bytes is not None and total_bytes + staged.stat().st_size > max_bytes:
            raise ValueError("export_byte_budget_exceeded")
        os.link(staged, path)
        created.append(path)
        staged.unlink()
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        destination.rmdir()
        raise
    return str(path)


def _clip_side(connection, request, event_step, time, settings, maximum, *, backward):
    lower, upper = request.sql_args()
    predicate = "step < ? AND step >= ?" if backward else "step > ? AND step <= ?"
    order = "DESC" if backward else "ASC"
    rows = connection.execute(
        f"SELECT step, time_fs, gap_before, scf FROM frames WHERE {predicate} ORDER BY step {order}",
        (event_step, lower if backward else upper),
    )
    steps = []
    for row in rows:
        if row["time_fs"] is None or not time_in_window(
            row["time_fs"], time, settings.before_fs, settings.after_fs
        ):
            break
        if row["scf"] != "converged" and (request.converged_only or row["scf"] != "unknown"):
            break
        if row["gap_before"] and not backward:
            break
        steps.append(row["step"])
        if row["gap_before"] or len(steps) >= maximum:
            break
    return steps


def _event_window_reference(connection, request, event, settings):
    step, time = event["step"], event["time_fs"]
    anchor = connection.execute("SELECT gap_before FROM frames WHERE step=?", (step,)).fetchone()
    maximum = 129
    before = (
        []
        if anchor["gap_before"]
        else _clip_side(connection, request, step, time, settings, maximum, backward=True)
    )
    after = _clip_side(connection, request, step, time, settings, maximum, backward=False)
    refs = [
        dict(
            connection.execute(
                "SELECT step,time_fs,segment,native_step,source_frame,scf FROM frames WHERE step=?",
                (s,),
            ).fetchone()
        )
        for s in (before[0] if before else step, step, after[0] if after else step)
    ]
    return event | dict(
        nearest_before=refs[0] if before else None,
        observation=refs[1],
        nearest_after=refs[2] if after else None,
        observed_before_at_least=len(before),
        observed_after_at_least=len(after),
        counts_capped=len(before) == maximum or len(after) == maximum,
    )


def _event_clips(connection, request, entries, natoms, atom_budget):
    settings = request.pair_event or request.interface_event
    key = "pair_event" if request.pair_event else "interface_event"
    events = {item[key]["step"]: item[key]["time_fs"] for item in entries if key in item}
    clips, files, omitted = [], [], []
    seen = set()
    for event_step, time in sorted(events.items()):
        anchor = connection.execute(
            "SELECT gap_before FROM frames WHERE step=?", (event_step,)
        ).fetchone()
        before = (
            []
            if anchor["gap_before"]
            else _clip_side(
                connection,
                request,
                event_step,
                time,
                settings,
                request.event_clip_max_frames,
                backward=True,
            )
        )
        after = _clip_side(
            connection,
            request,
            event_step,
            time,
            settings,
            request.event_clip_max_frames,
            backward=False,
        )
        if not before or not after:
            omitted.append(
                dict(event_step=event_step, reason="event_not_bracketed_by_trusted_frames")
            )
            continue
        steps = [*reversed(before), event_step, *after]
        if seen.intersection(steps):
            omitted.append(dict(event_step=event_step, reason="overlap_with_exported_clip"))
            continue
        if len(seen) + len(steps) > request.event_clip_max_frames or (
            atom_budget is not None
            and (len(seen) + len(steps) + len(entries)) * natoms > atom_budget
        ):
            raise ValueError("event_clip_geometry_budget_exceeded_narrow_the_window")
        seen.update(steps)
        name = f"event-{event_step}.extxyz"
        frames, origins = [], []
        for step in steps:
            frame = read_aimd_frame(connection, step)
            identity = selection_frame_identity(frame)
            atoms = _atoms(identity["geometry"], identity["frame_id"])
            atoms.info.update(aimd_step=step, aimd_time_fs=frame["time_fs"])
            frames.append(atoms)
            origins.append(
                dict(
                    step=step,
                    time_fs=frame["time_fs"],
                    scf=frame["scf"],
                    frame_id=identity["frame_id"],
                    source={key: frame[key] for key in ("segment", "native_step", "source_frame")},
                )
            )
        clips.append(dict(event_step=event_step, filename=name, frames=origins))
        files.append((name, frames))
    return clips, files, omitted


def export_aimd_frames(
    store_path: str | Path,
    options: dict,
    destination: str | Path | None = None,
    *,
    check_source=None,
    max_selection_atoms: int | None = None,
    feedback=None,
    retry_disagreement=None,
    event_page=None,
    frame_page=None,
    cache_selection=False,
    expected_evidence_sha256=None,
    feedback_evidence=None,
    prior_event_manifests=None,
) -> dict:
    """Select frames under one read snapshot and optionally export a re-label bundle."""
    request = SelectionOptions.model_validate(options)
    if request.event_clip_max_frames is not None and destination is None:
        raise ValueError("event clip export requires a new destination")
    if request.static_geometry_format is not None and destination is None:
        raise ValueError("static geometry export requires a new destination")
    if frame_page is not None and (destination is not None or event_page is not None):
        raise ValueError("frame_page requires a selection without destination or event_page")
    if cache_selection and frame_page is None:
        raise ValueError("cache_selection requires frame_page")
    if request.static_steps is not None and (event_page is not None or feedback is not None or prior_event_manifests):
        raise ValueError("static_steps excludes event and feedback selection")
    clip_files = []
    with trajectory_snapshot(
        store_path,
        check_source=check_source,
        cache_write=cache_selection,
        recheck_sources=frame_page is not None,
    ) as connection:
        metadata = trajectory_metadata(
            connection, extent=(
                request.static_steps is None and event_page is None and request.minimum_spacing_fs is None
            )
        )
        order = static_order(metadata["symbols"], request.vasp_species_order)
        result, entries, previous = _representatives(
            connection,
            metadata,
            request,
            feedback,
            retry_disagreement,
            event_page,
            frame_page,
            cache_selection,
            expected_evidence_sha256,
            feedback_evidence,
            prior_event_manifests or {},
        )
        if (
            max_selection_atoms is not None
            and len(entries) * len(metadata["symbols"]) > max_selection_atoms
        ):
            raise ValueError("selected_geometry_budget_exceeded_narrow_the_window_or_strata")
        manifest = dict(
            schema_version=EXPORT_SCHEMA,
            settings=request.model_dump(mode="json"),
            scientific_qualification="not_evaluated",
            source_segments=metadata["segments"],
            **result,
            frames=[],
            file_sha256={},
        )
        if metadata["segments"] and "mlmd" in metadata["segments"][0]["companions"]:
            manifest["mlmd"] = metadata["segments"][0]["companions"]["mlmd"] | {
                "potential_energy_origin": "model_prediction_not_dft"
            }
        if prior_event_manifests:
            manifest["prior_event_manifest_sha256"] = sorted(prior_event_manifests)
        for target in entries:
            frame = read_selection_identity(connection, metadata, target["step"])
            stale = metadata.get("parser_refresh_from_segment")
            if (request.static_geometry_format and stale is not None
                    and frame["source"]["segment"] >= stale):
                # Historic .cell readers, for example, can return a transposed
                # lattice despite unchanged files. Leave read-only inspection
                # and independently verified earlier segments available.
                repair = (
                    "rebuild gap repairs in a new store from the original segments"
                    if stale and any(s["source"].get("fill_missing_steps") for s in metadata["segments"][stale:])
                    else f"ingest the original suffix with start_segment={stale}, replace_changed_suffix=true "
                         "and expected_last_step for each sealed segment"
                )
                raise ValueError(
                    f"static step {target['step']} requires parser refresh: inspect the sources, then {repair}"
                )
            # Keep these annotations outside the immutable selection identity:
            # older manifests did not include a per-frame optimization review.
            source = frame["source"]
            segment = metadata["segments"][source["segment"]]
            companions = segment.get("companions", {})
            review = cp2k_optimization_evidence(companions, source["native_step"], frame["source_scf"])
            if review or companions.get("cp2k_input", {}).get("run_type") == "GEO_OPT":
                review.setdefault("source_optimization_termination", "unverified")
                review.setdefault("cp2k_optimization_frame", dict(
                    role="unverified", reason="missing_frame_evidence_reingest_original_logs_in_new_store"
                ))
                if source["segment"]:
                    review.setdefault("source_optimization_boundary", dict(check="unverified"))
                frame.update(review)
                frame["cp2k_optimization_scope"] = (
                    "Segment-local role only. Check the preceding boundary separately. "
                    "Geometry export carries no constraints, restart state or single-point label."
                )
            manifest["frames"].append({**frame, **target})
        if event_page is None and (request.pair_event or request.interface_event):
            manifest["event_source_sha256"] = _event_source_digest(metadata["segments"])
        if request.event_clip_max_frames is not None:
            clips, clip_files, omitted = _event_clips(
                connection, request, entries, len(metadata["symbols"]), max_selection_atoms
            )
            manifest.update(event_clips=clips, omitted_event_clips=omitted)
        history = dict(previous["history"]) if previous else {}
        history.update({str(item["step"]): item["geometry_sha256"] for item in manifest["frames"]})
        manifest["proposal_geometry_by_step"] = history
        manifest["proposal_source_by_step"] = (previous["proposal_sources"] if previous else {}) | {
            str(frame["step"]): frame["frame_id"] for frame in manifest["frames"]
        }
        if metadata["segments"]:
            manifest["trajectory_id"] = metadata["segments"][0]["source"].get("trajectory_id")
        if previous:
            manifest["feedback"] = previous["summary"] | {
                "selected_retry_steps": sorted(
                    set(previous["summary"]["requested_retry_steps"])
                    & {item["step"] for item in entries}
                ),
            }
    if destination is not None and manifest["frames"]:
        files = []
        for frame in manifest["frames"]:
            atoms = _atoms(frame["geometry"], frame["frame_id"])
            files.append((frame["filename"], atoms))
            if request.static_geometry_format is not None:
                geometry, payload = static_geometry(
                    atoms,
                    frame["frame_id"],
                    request.static_geometry_format,
                    request.vasp_species_order,
                    order,
                )
                frame["static_geometry"] = geometry
                files.append((geometry["filename"], payload))
        manifest["manifest_path"] = _write_new_bundle(
            Path(destination).resolve(),
            [*files, *clip_files],
            manifest,
            max_bytes=request.max_export_bytes,
        )
    return manifest


def _representatives(
    connection,
    metadata,
    request,
    feedback,
    disagreement,
    event_page,
    frame_page,
    cache_selection,
    expected_evidence,
    feedback_evidence,
    prior_event_manifests,
):
    if request.static_steps is not None:
        entries = []
        for step in sorted(request.static_steps):
            row = connection.execute("SELECT time_fs, scf FROM frames WHERE step=?", (step,)).fetchone()
            if row is None:
                raise ValueError(f"static geometry step {step} is not committed")
            if row["scf"] not in {"unknown", "converged"} or (
                request.converged_only and row["scf"] != "converged"
            ):
                raise ValueError(f"static geometry step {step} lacks the required SCF evidence")
            entries.append(dict(step=step, time_fs=row["time_fs"]))
        return dict(
            status="ok", selection_basis="explicit_static_steps", candidate_rows_scanned=len(entries)
        ), entries, None
    cached = None
    if frame_page is not None:
        offset, limit = frame_page
        page_schema = SELECTION_PAGE_SCHEMA
        if any(metadata["pbc"]) and not all(metadata["pbc"]):
            page_schema += ":periodic_subspace_mic"
        evidence = _digest(
            [
                page_schema,
                request.model_dump(mode="json", exclude={"static_steps"}),
                feedback_evidence if feedback_evidence is not None else (feedback, disagreement),
                sorted(prior_event_manifests),
                metadata["segments"],
            ]
        )
        if expected_evidence not in (None, evidence):
            raise ValueError("analysis evidence changed since the preceding page")
        try:
            cached = read_selection_page(connection, evidence, offset, limit)
        except SelectionCacheError:
            if not cache_selection:
                raise
    if cached is not None:
        result, previous, entries, count = cached
        cache_status = "hit"
        result["candidate_rows_scanned"] = 0
    else:
        state = _feedback_state(connection, metadata, feedback)
        if disagreement is not None:
            if state is None or not disagreement["scores"].keys() <= state["retries"]:
                raise ValueError("force disagreement scores require explicit retry steps")
            state["disagreement"] = disagreement
        prior_events = set().union(*prior_event_manifests.values())
        result = _selection(
            connection, metadata, request, state, event_page=event_page, prior_events=prior_events
        )
        entries = result.pop("selected", [])
        previous = _selection_feedback(state, disagreement)
        if frame_page is None:
            return result, entries, previous
        count = len(entries)
        cache_status = "uncached"
        if cache_selection and result["status"] != "blocked":
            write_selection_pages(connection, evidence, result, previous, entries)
            cache_status = "materialized"
        entries = entries[offset : offset + limit]
    result.update(
        evidence_sha256=evidence,
        selection_cache=cache_status,
        selected_frame_count=count,
        frame_page=dict(
            count=count,
            offset=offset,
            next_offset=offset + limit if offset + limit < count else None,
        ),
    )
    return result, entries, previous


def _selection_feedback(state, disagreement):
    if state is None:
        return None
    summary = dict(
        split=state["split"],
        accepted_count=len(state["accepted"]),
        requested_retry_steps=sorted(state["retries"]),
        unavailable_steps=state["unavailable"],
        retry_evidence=state["retry_evidence"],
    )
    if disagreement is not None:
        summary["force_disagreement"] = dict(
            source_ref=disagreement["source_ref"], unit="eV/angstrom"
        )
    return dict(
        history={str(step): digest for step, digest in state["history"].items()},
        proposal_sources=state["proposal_sources"],
        summary=summary,
    )


def read_selection_identity(connection, metadata, step):
    """Match a selected frame to its clock and source without decoding dense forces."""
    row = connection.execute(
        "SELECT time_fs, segment, native_step, source_frame, structure, scf, "
        "forces IS NOT NULL AS has_forces "
        "FROM frames WHERE step=?",
        (step,),
    ).fetchone()
    if row is None:
        raise ValueError(f"no committed AIMD frame at step {step}")
    structure = json.loads(row["structure"])
    segment = metadata["segments"][row["segment"]]
    frame = dict(
        row,
        symbols=metadata["symbols"],
        pbc=metadata["pbc"],
        artifacts=segment["artifacts"],
        source=segment["source"],
        cell_angstrom=structure["cell_angstrom"],
        positions_angstrom=structure["positions_angstrom"],
    )
    identity = selection_frame_identity(frame, source_forces_present=bool(row["has_forces"]))
    return dict(identity, time_fs=row["time_fs"])


def selection_frame_identity(frame, *, source_forces_present=None) -> dict:
    geometry = {
        key: frame[key] for key in ("symbols", "pbc", "cell_angstrom", "positions_angstrom")
    }
    source = {
        **{key: frame[key] for key in ("segment", "native_step", "source_frame", "artifacts")},
        **{key: frame["source"][key] for key in ("task_ref", "method_ref", "source_kind")},
    }
    if identity := frame["source"].get("trajectory_id"):
        source["trajectory_id"] = identity
    frame_id = _digest(dict(geometry=geometry, source=source))
    return dict(
        frame_id=frame_id,
        source=source,
        geometry=geometry,
        geometry_sha256=_digest(geometry),
        filename=f"{frame_id}.extxyz",
        source_scf=frame["scf"],
        source_forces_present=(
            frame["forces_ev_per_angstrom"] is not None
            if source_forces_present is None
            else source_forces_present
        ),
        import_status="needs_dft_label",
        atom_index_base=0,
    )


def _atoms(geometry, frame_id):
    return Atoms(
        geometry["symbols"],
        positions=geometry["positions_angstrom"],
        cell=geometry["cell_angstrom"],
        pbc=geometry["pbc"],
        info={"aimd_frame_id": frame_id},
    )


def static_order(
    symbols: list[str], species: list[str] | None
) -> tuple[list[int], list[int]] | None:
    """Both zero-based permutations for a stable grouping by the requested species."""
    if not species:
        return None
    if len(set(species)) != len(species) or set(species) != set(symbols):
        raise ValueError("vasp_species_order must list each selected element exactly once")
    ranks = {symbol: i for i, symbol in enumerate(species)}
    label_to_source = sorted(range(len(symbols)), key=lambda i: ranks[symbols[i]])
    return label_to_source, np.argsort(label_to_source).tolist()


def static_geometry(
    atoms: Atoms,
    stem: str,
    engine: str,
    species: list[str] | None,
    order: tuple[list[int], list[int]] | None,
) -> tuple[dict[str, Any], Atoms | str]:
    """Return geometry only. No run settings, labels or energy are inferred."""
    if engine in {"vasp", "qe"} and not all(atoms.pbc):
        raise ValueError(f"{engine.upper()} static geometry requires three periodic axes")
    extension, run_type = {
        "vasp": ("vasp", "IBRION=-1, NSW=0"),
        "cp2k": ("xyz", "ENERGY_FORCE"),
        "qe": ("qe-cards", "calculation='scf', ibrav=0"),
    }[engine]
    metadata: dict[str, Any] = dict(
        engine=engine,
        filename=f"{stem}.{extension}",
        atom_index_base=0,
        atom_order="same_as_selection",
        cell_angstrom=atoms.cell.array.tolist(),
        pbc=atoms.pbc.tolist(),
        required_run_type=run_type,
    )
    if order is not None:
        label_to_source, source_to_label = order
        atoms = atoms[label_to_source]
        metadata.update(
            atom_order="stable_species_groups",
            species_order=species,
            label_to_source_atom_index=label_to_source,
            source_to_label_atom_index=source_to_label,
        )
    return metadata, _qe_geometry_cards(atoms) if engine == "qe" else atoms


def _qe_geometry_cards(atoms: Atoms) -> str:
    def xyz(row: Any) -> str:
        return " ".join(format(float(value), ".17g") for value in row)

    lines = [
        "CELL_PARAMETERS angstrom",
        *(xyz(vector) for vector in atoms.cell.array),
        "ATOMIC_POSITIONS angstrom",
        *(f"{atom.symbol} {xyz(atom.position)}" for atom in atoms),
    ]
    return "\n".join(lines) + "\n"


class DFTLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    frame_id: str
    method_ref: str = Field(min_length=1)
    task_ref: str = Field(min_length=1)
    artifact_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    artifact_refs: dict[str, dict] = Field(default_factory=dict)
    scf_status: Literal["converged", "failed", "unknown"]
    source_kind: Literal["native_output", "replay", "synthetic", "unknown"] = "unknown"
    symbols: list[str]
    pbc: tuple[bool, bool, bool]
    positions_angstrom: list[list[float]]
    cell_angstrom: list[list[float]]
    forces_ev_per_angstrom: list[list[float]]
    energy_ev: float
    energy_kind: str = Field(min_length=1)
    unit_conversion: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    qe_upf_review: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    qe_input_cutoffs_ry: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    qe_kpoint_review: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    qe_smearing: dict | None = Field(default=None, exclude_if=lambda value: value is None)
    source_to_label_atom_index: list[StrictInt]
    stress_ev_per_angstrom3: list[float] | None = Field(default=None, min_length=6, max_length=6)
    force_source: str | None = None


def read_single_point_frame(store, *, check_source=None):
    """Require one observed configuration for both label preview and binding."""
    with trajectory_snapshot(store, check_source=check_source) as connection:
        steps = connection.execute("SELECT step FROM frames LIMIT 2").fetchall()
        if len(steps) != 1:
            raise ValueError("DFT label cache must contain exactly one observed frame")
        return read_aimd_frame(connection, steps[0][0])


def aimd_dft_label_from_store(
    label_store_path: str | Path,
    label_step: int,
    frame_id: str,
    *,
    energy_kind: Literal["potential_ev", "electronic_free_energy_ev"],
    source_to_label_atom_index: list[int],
    check_source=None,
) -> dict:
    """Build a relabel record from parsed single-point output and its source receipts."""
    frame = read_single_point_frame(label_store_path, check_source=check_source)
    if frame["step"] != label_step:
        raise ValueError(f"no committed AIMD frame at step {label_step}")
    return aimd_dft_label_from_frame(frame, frame_id, energy_kind, source_to_label_atom_index)


def _check_qe_label(review, upf):
    if upf and upf.get("check") == "conflict":
        raise ValueError(
            "PWscf pseudopotential conflict; inspect qe_upf_review and verify the paired input, "
            "stdout and explicit UPF copies"
        )
    if review and review.get("check") == "off_grid":
        raise ValueError(
            "PWscf off_grid: printed k point "
            f"#{review.get('first_off_grid_1based', '?')} conflicts with input K_POINTS; "
            "inspect the frame and verify the paired input, mesh and offsets"
        )


def aimd_dft_label_from_frame(frame, frame_id, energy_kind, source_to_label_atom_index) -> dict:
    if "parser_refresh_from_segment" in frame:
        raise ValueError("refresh native evidence with replace_changed_suffix before DFT labeling")
    if energy_kind not in {"potential_ev", "electronic_free_energy_ev"}:
        raise ValueError("choose the explicitly parsed potential or electronic free energy")
    source = frame["source"]
    mode = frame["source_calculation_mode"]
    if source["source_kind"] == "unknown":
        raise ValueError("DFT label source kind is unknown")
    if source["format"] == "qe_pw_output" and mode != "single_point":
        raise ValueError(
            "PWscf labels require an aligned SCF input and confirmed single-point output"
        )
    if mode not in {"single_point", "unknown"} or (
        mode == "unknown" and source["source_kind"] == "native_output"
    ):
        raise ValueError("DFT label requires verified single-point output")
    _check_qe_label(frame.get("qe_kpoint_review"), frame.get("qe_upf_review"))
    if frame.get("qe_smearing", {}).get("check") == "conflict":
        raise ValueError("PWscf input/output smearing conflict; inspect the frame and verify the paired files")
    energy = frame["thermo"].get(energy_kind)
    if energy is None or frame["forces_ev_per_angstrom"] is None:
        raise ValueError("the label step requires the chosen energy convention and native forces")
    if sorted(source_to_label_atom_index) != list(range(len(frame["symbols"]))):
        raise ValueError("source_to_label_atom_index must be a complete zero-based permutation")
    scf = {"limit_reached": "failed", "failed": "failed", "converged": "converged"}.get(
        frame["scf"], "unknown"
    )
    return DFTLabel(
        frame_id=frame_id,
        method_ref=source["method_ref"],
        task_ref=source["task_ref"],
        artifact_sha256=frame["artifacts"]["path"]["sha256"],
        artifact_refs=frame["artifacts"],
        scf_status=scf,
        source_kind=source["source_kind"],
        symbols=frame["symbols"],
        pbc=frame["pbc"],
        cell_angstrom=frame["cell_angstrom"],
        positions_angstrom=frame["positions_angstrom"],
        forces_ev_per_angstrom=frame["forces_ev_per_angstrom"],
        energy_ev=energy,
        energy_kind=energy_kind,
        unit_conversion=frame.get("unit_conversion"),
        qe_upf_review=frame.get("qe_upf_review"),
        qe_input_cutoffs_ry=frame.get("qe_input_cutoffs_ry"),
        qe_kpoint_review=frame.get("qe_kpoint_review"),
        qe_smearing=frame.get("qe_smearing"),
        source_to_label_atom_index=source_to_label_atom_index,
        stress_ev_per_angstrom3=frame.get("stress_ev_per_angstrom3"),
        force_source=frame.get("force_source"),
    ).model_dump(mode="json")


def _accept_label(frame, label, method_ref, energy_kind):
    _check_qe_label(label.qe_kpoint_review, label.qe_upf_review)
    if label.scf_status != "converged":
        raise ValueError("label SCF convergence required")
    if label.method_ref != method_ref or label.energy_kind != energy_kind:
        raise ValueError("label method or energy convention differs from requested training set")
    geometry = frame["geometry"]
    count = len(geometry["symbols"])
    mapping = label.source_to_label_atom_index
    if sorted(mapping) != list(range(count)) or len(label.symbols) != count:
        raise ValueError("source_to_label_atom_index must be a complete zero-based permutation")
    for i, j in enumerate(mapping):
        if label.symbols[j] != geometry["symbols"][i]:
            raise ValueError(
                "ordered elements disagree under the supplied map: "
                f"zero-based source atom {i} ({geometry['symbols'][i]}) maps to label atom {j} ({label.symbols[j]})"
            )
    cell, positions, forces = map(
        np.asarray, (label.cell_angstrom, label.positions_angstrom, label.forces_ev_per_angstrom)
    )
    if cell.shape != (3, 3) or positions.shape != (count, 3) or forces.shape != (count, 3):
        raise ValueError("invalid DFT cell, coordinate or force shape")
    if tuple(geometry["pbc"]) != label.pbc or not np.allclose(
        cell, geometry["cell_angstrom"], rtol=0, atol=2e-6
    ):
        raise ValueError("DFT label changed cell or periodic boundary flags")
    _, distances = find_mic(positions[mapping] - geometry["positions_angstrom"], cell, label.pbc)
    if np.max(distances) > 2e-5:
        i = int(np.argmax(distances))
        raise ValueError(
            "DFT label changed geometry after atom mapping and MIC: "
            f"zero-based source atom {i} to label atom {mapping[i]}, "
            f"maximum displacement {distances[i]:.8g} angstrom > 2e-5; verify coordinates and units"
        )
    return forces[mapping].tolist(), float(np.max(distances))


def _qe_label_contract(records, rejected, previous):
    """Do not let a shared method name, rounded stdout or input order choose a width."""
    pinned = (previous or {}).get("qe_smearing_contract")
    prior_frames = bool((previous or {}).get("frame_ids"))
    candidates = []
    for record in records:
        label = record["label"]
        review = label.get("qe_smearing")
        if review is None and not (
            label.get("force_source") == "qe_pwscf" and label["energy_kind"] == "electronic_free_energy_ev"
        ):
            candidates.append((record, None))
            continue
        review = review or {}
        width = review.get("input_degauss_ry")
        if (
            label["energy_kind"] != "electronic_free_energy_ev"
            or review.get("check") != "compatible_at_printed_precision"
            or review.get("input_kind") not in ("gaussian", "gauss")
            or type(width) not in (float, int) or width <= 0 or not math.isfinite(width)
        ):
            rejected.append(dict(
                frame_id=record["frame_id"], task_ref=label["task_ref"], qe_smearing=review,
                reason="QE free-energy training requires verified Gaussian smearing and explicit input degauss (Ry)",
            ))
            continue
        candidates.append((record, dict(kind="gaussian", degauss_ry=width)))

    # Older lineages do not establish any QE width. Never infer one retroactively.
    target = pinned
    if not prior_frames and not pinned and candidates:
        target = candidates[0][1]
    ambiguous = not prior_frames and not pinned and any(row != target for _, row in candidates)
    kept = []
    for record, contract in candidates:
        if ambiguous or contract != target:
            label = record["label"]
            rejected.append(dict(
                frame_id=record["frame_id"], task_ref=label["task_ref"], qe_smearing=label.get("qe_smearing"),
                reason=("Mixed QE smearing settings; split the batch by exact input width"
                        if ambiguous else "QE smearing differs from or is absent in the pinned training lineage"),
            ))
        else:
            kept.append(record)
    return kept, None if ambiguous else target


def bind_aimd_dft_labels(
    manifest: dict,
    labels: list[dict],
    *,
    method_ref: str,
    energy_kind: str,
    destination: str | Path | None = None,
    max_export_bytes: int | None = None,
    source_rejections: list[dict] | None = None,
    mlp_split: str | None = None,
    mlp_energy_reference: str | None = None,
    previous_mlp_lineage: dict | None = None,
    selection_manifest_sha256: str | None = None,
    reused_labels: list[dict] | None = None,
    label_stores_read: int | None = None,
    retracted_labels=(),
) -> dict:
    """Join already parsed eV / eV Å⁻¹ single-point results to the original frame order."""
    if manifest.get("schema_version") != EXPORT_SCHEMA or not method_ref or not energy_kind:
        raise ValueError("selection manifest, method_ref and energy_kind are required")
    frames = {frame["frame_id"]: frame for frame in manifest["frames"]}
    if len(frames) != len(manifest["frames"]):
        raise ValueError("duplicate frame IDs in manifest")
    for key, frame in frames.items():
        if not re.fullmatch(r"[a-f0-9]{64}", key) or frame.get("filename") != f"{key}.extxyz":
            raise ValueError("selection filename must be the frame SHA-256 plus .extxyz")
        if (
            _digest(frame["geometry"]) != frame["geometry_sha256"]
            or _digest(dict(geometry=frame["geometry"], source=frame["source"])) != key
        ):
            raise ValueError("selection manifest geometry or source digest disagrees")
    parsed = [DFTLabel.model_validate(raw) for raw in labels]
    rejected = list(source_rejections or [])
    reused = reused_labels or []
    present = [label.frame_id for label in parsed] + [
        item["frame_id"] for item in (*rejected, *reused)
    ]
    if len(set(present)) != len(present):
        raise ValueError("duplicate DFT labels for one frame")
    accepted = []
    for label in sorted(parsed, key=lambda item: item.frame_id):
        frame = frames.get(label.frame_id)
        try:
            if frame is None:
                raise ValueError("label frame ID is absent from the selection")
            forces, position_error = _accept_label(frame, label, method_ref, energy_kind)
        except ValueError as exc:
            refusal = dict(frame_id=label.frame_id, reason=str(exc))
            if frame is not None and "source_scf" in frame:
                refusal.update(source_scf=frame["source_scf"], candidate_scf=label.scf_status)
            rejected.append(refusal)
            continue
        accepted.append(
            dict(
                frame_id=label.frame_id,
                frame=frame,
                label=label.model_dump(mode="json"),
                mapped_forces_ev_per_angstrom=forces,
                max_geometry_error_angstrom=position_error,
            )
        )
    accepted, smearing = _qe_label_contract(accepted, rejected, previous_mlp_lineage)
    mlp_data = {}
    if mlp_split is not None:
        accepted, mlp_data = _mlp_backfill(
            accepted,
            rejected,
            method_ref,
            energy_kind,
            mlp_split,
            mlp_energy_reference,
            previous_mlp_lineage,
            _trajectory_artifacts(manifest.get("source_segments", [])),
            _trajectory_tasks(manifest.get("source_segments", [])),
        )
        mlp_data.update(
            feedback_trajectory_id=manifest.get("trajectory_id"),
            feedback_split=mlp_split,
        )
    if smearing and (accepted or (previous_mlp_lineage or {}).get("qe_smearing_contract")):
        mlp_data["qe_smearing_contract"] = smearing
        if mlp_split is not None:
            mlp_data["mlp_lineage"]["qe_smearing_contract"] = smearing
    replacement_ids = set(retracted_labels) & set(present)
    failures = [item for item in rejected if item["frame_id"] in replacement_ids]
    if failures:
        raise ValueError(f"replacement label rejected before withdrawal: {failures[0]['reason']}")
    result = dict(
        schema_version=EXPORT_SCHEMA,
        selection_manifest_sha256=selection_manifest_sha256,
        method_ref=method_ref,
        energy_kind=energy_kind,
        accepted=accepted,
        rejected=rejected,
        reused_labels=reused,
        label_stores_read=label_stores_read,
        retracted_frame_ids=sorted(retracted_labels),
        file_sha256={},
        missing_frame_ids=sorted(set(frames) - set(present)),
        scientific_qualification="not_evaluated",
        force_units="eV/angstrom",
        energy_units="eV",
        stress_units="eV/angstrom^3",
        stress_sign="tensile_positive",
        accepted_by_source_kind=dict(
            Counter(record["label"]["source_kind"] for record in accepted)
        ),
        status="ok"
        if (accepted or reused) and len(accepted) + len(reused) == len(frames) and not rejected
        else "partial",
        **mlp_data,
    )
    if destination is not None and (accepted or mlp_split is not None):
        result["manifest_path"] = _write_new_bundle(
            Path(destination).resolve(),
            _training_files(accepted),
            result,
            max_bytes=max_export_bytes,
        )
    return result


def _surface_contract(label):
    """Narrow exchange case: a native QE slab, not proof of trainer support."""
    if all(label["pbc"]):
        return None
    if label["pbc"] != [True, True, False] or (
        label["source_kind"] != "native_output" or label.get("force_source") != "qe_pwscf"
    ):
        raise ValueError(
            "partial PBC exchange requires native QE slab labels with pbc=[true,true,false]"
        )
    review = label.get("qe_kpoint_review") or {}
    grid = review.get("declared") or {}
    cuts = label.get("qe_input_cutoffs_ry") or {}
    if (
        review.get("check") != "on_grid"
        or grid.get("card") != "automatic"
        or len(grid.get("mesh", [])) != 3
        or len(grid.get("offsets", [])) != 3
        or grid["mesh"][2] != 1
        or grid["offsets"][2] != 0
    ):
        raise ValueError(
            "QE slab exchange requires a checked automatic grid with one unshifted normal point"
        )
    if set(cuts) != {"ecutwfc", "ecutrho"} or not all(
        type(v) in (float, int) and math.isfinite(v) and v > 0 for v in cuts.values()
    ):
        raise ValueError("re-ingest the paired QE input with explicit ecutwfc and ecutrho (Ry)")
    refs = label["artifact_refs"]
    upf = label.get("qe_upf_review") or {}
    digests = {
        key.removeprefix("qe_upf:"): item.get("sha256")
        for key, item in refs.items()
        if key.startswith("qe_upf:")
    }
    if (
        upf.get("check") != "matched"
        or not digests
        or set(digests) != set(upf.get("declared", {}).values())
        or refs.get("path", {}).get("sha256") != label["artifact_sha256"]
        or not all(
            re.fullmatch("[0-9a-f]{64}", value or "")
            for value in [*digests.values(), refs.get("input_path", {}).get("sha256")]
        )
    ):
        raise ValueError("QE slab exchange requires matched UPFs and paired input/output hashes")
    return dict(pbc=label["pbc"], kpoints=grid, input_cutoffs_ry=cuts, upf_sha256=digests)


def _mlp_backfill(accepted, rejected, method, energy, split, reference, previous, artifacts, tasks):
    kind = {"electronic_free_energy_ev": "free_energy", "potential_ev": "total_energy"}.get(energy)
    if kind is None or split not in {"train", "validation", "test"} or not reference:
        raise ValueError("MLP handoff requires a valid split and energy reference")
    contract = {"method_ref": method, "energy_kind": kind, "energy_reference": reference}
    if previous is not None and previous.get("contract") != contract:
        raise ValueError("MLP reference or method differs from previous iteration")
    groups = dict(previous["trajectory_splits"]) if previous else {}
    artifact_splits = dict(previous.get("trajectory_artifact_splits", {})) if previous else {}
    task_splits = dict(previous.get("trajectory_task_splits", {})) if previous else {}
    geometry_splits = dict(previous["geometry_splits"]) if previous else {}
    frame_ids = set(previous["frame_ids"]) if previous else set()
    trajectory_steps = {
        identity: set(steps)
        for identity, steps in (previous.get("trajectory_steps", {}) if previous else {}).items()
    }
    trajectory_frame_ids = {
        identity: dict(ids)
        for identity, ids in (previous.get("trajectory_frame_ids", {}) if previous else {}).items()
    }
    label_receipts = dict(previous.get("dft_task_receipts", {})) if previous else {}
    label_tasks = dict(previous.get("frame_label_tasks", {})) if previous else {}
    withdrawn = previous.get("retracted_label_tasks", {}) if previous else {}
    bindings, retained = {}, []
    candidates = []
    for record in accepted:
        try:
            candidates.append((record, _surface_contract(record["label"])))
        except ValueError as exc:
            rejected.append(dict(frame_id=record["frame_id"], reason=str(exc)))
    surface = (previous or {}).get("qe_surface_contract")
    if not frame_ids and not surface and candidates:
        surface = candidates[0][1]
        if any(candidate != surface for _, candidate in candidates):
            for record, _ in candidates:
                rejected.append(dict(frame_id=record["frame_id"], reason="mixed QE surface settings; split the batch"))
            candidates, surface = [], None
    for record, candidate in candidates:
        frame, label = record["frame"], record["label"]
        identity = frame["source"].get("trajectory_id")
        source_hashes = artifacts | {frame["source"]["artifacts"]["path"]["sha256"]}
        source_task = frame["source"].get("task_ref")
        source_tasks = tasks | ({source_task} if source_task else set())
        geometry = frame["geometry"]
        label_receipt = _digest(
            dict(
                primary=label["artifact_sha256"],
                artifacts={
                    role: receipt["sha256"] for role, receipt in label["artifact_refs"].items()
                },
            )
        )
        cell = np.asarray(geometry["cell_angstrom"])
        reason = None
        if candidate != surface:
            reason = "QE surface axes, grid, input cutoffs or UPFs differ from the pinned lineage"
        elif not identity:
            reason = "MLP handoff requires a declared mother trajectory ID"
        elif identity in groups and groups[identity] != split:
            reason = "mother trajectory already belongs to a different MLP split"
        elif any(artifact_splits.get(digest, split) != split for digest in source_hashes):
            reason = (
                "mother trajectory coordinate artifact already belongs to a different MLP split"
            )
        elif any(task_splits.get(task, split) != split for task in source_tasks):
            reason = "mother trajectory source task already belongs to a different MLP split"
        elif frame["frame_id"] in frame_ids or frame["step"] in trajectory_steps.get(identity, ()):
            reason = "frame already belongs to a previous MLP iteration"
        elif label["task_ref"] in withdrawn.get(frame["frame_id"], ()):
            reason = "DFT task was withdrawn from this MLP lineage"
        elif label_receipts.get(label["task_ref"], label_receipt) != label_receipt:
            reason = "DFT task source artifacts changed since an accepted label"
        elif (
            len(geometry["symbols"]) > 128
            or np.max(np.abs(cell)) > 150
            or np.linalg.det(cell) <= 1e-6
            or np.linalg.cond(cell) > 200
            or np.max(np.abs(geometry["positions_angstrom"])) > 1e5
        ):
            reason = "geometry is outside the current MLP reader bounds"
        evidence = {"synthetic": "synthetic", "replay": "replay", "native_output": "native"}.get(
            label["source_kind"]
        )
        if evidence is None and reason is None:
            reason = "label evidence is not usable for MLP"
        key = frame["geometry_sha256"]
        if key in geometry_splits and geometry_splits[key] != split and reason is None:
            reason = "geometry already belongs to a different MLP split"
        if reason is not None:
            rejected.append(dict(frame_id=frame["frame_id"], reason=reason))
            continue
        groups[identity] = split
        artifact_splits.update(dict.fromkeys(source_hashes, split))
        task_splits.update(dict.fromkeys(source_tasks, split))
        geometry_splits[key] = split
        frame_ids.add(frame["frame_id"])
        trajectory_steps.setdefault(identity, set()).add(frame["step"])
        trajectory_frame_ids.setdefault(identity, {})[str(frame["step"])] = frame["frame_id"]
        label_receipts[label["task_ref"]] = label_receipt
        label_tasks[frame["frame_id"]] = label["task_ref"]
        retained.append(record)
        bindings[frame["filename"]] = dict(
            frame_id=frame["frame_id"],
            parent_id=identity,
            trajectory_id=identity,
            split=split,
            source=dict(
                evidence_kind=evidence,
                source_ref=label["task_ref"],
                source_frame_index=0,
                source_version=EXPORT_SCHEMA,
                electronic_converged=True,
                origin_trajectory_ref=identity,
                **contract,
            ),
        )
    return retained, dict(
        mlp_bindings=bindings,
        mlp_lineage=dict(
            **({"qe_surface_contract": surface} if surface and (retained or (previous or {}).get("qe_surface_contract")) else {}),
            contract=contract,
            trajectory_splits=groups,
            trajectory_artifact_splits=artifact_splits,
            trajectory_task_splits=task_splits,
            trajectory_frame_ids=trajectory_frame_ids,
            dft_task_receipts=label_receipts,
            frame_label_tasks=label_tasks,
            retracted_label_tasks=withdrawn,
            geometry_splits=geometry_splits,
            frame_ids=sorted(frame_ids),
            trajectory_steps={
                identity: sorted(steps) for identity, steps in trajectory_steps.items()
            },
        ),
    )


def _training_files(accepted):
    for record in accepted:
        frame = record["frame"]
        label = record["label"]
        atoms = _atoms(frame["geometry"], frame["frame_id"])
        atoms.info["dft_source_kind"] = label["source_kind"]
        channel = "energy"
        if review := label.get("qe_smearing"):
            channel = "free_energy"
            atoms.info.update(energy_kind=channel, qe_smearing="gaussian", qe_degauss_ry=review["input_degauss_ry"])
        atoms.calc = SinglePointCalculator(
            atoms,
            **{channel: label["energy_ev"]},
            forces=np.asarray(record["mapped_forces_ev_per_angstrom"]),
            **(
                {"stress": np.asarray(label["stress_ev_per_angstrom3"])}
                if label["stress_ev_per_angstrom3"] is not None
                else {}
            ),
        )
        yield frame["filename"], atoms
