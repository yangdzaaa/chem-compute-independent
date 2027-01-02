"""Per-replica whole-molecule coordination around an interfacial atom."""

from collections import Counter
from itertools import pairwise

import numpy as np

from chem_compute_md.hbond_dynamics import dynamics


def combine_shells(runs):
    def summary(data):
        return dict(
            mean=float(np.mean(data)), replica_sem=float(np.std(data, ddof=1) / np.sqrt(len(data)))
        )

    probabilities = []
    for run in runs:
        shell = run["shell"]
        probabilities.append(
            {
                (s["coordination"], s["carbon"], s["nitrogen"]): s["probability"]
                for s in shell["states"]
            }
        )
        if shell["representative"]:
            shell["representative"]["seed"] = run["seed"]
    return dict(
        coordination=summary([run["shell"]["mean_coordination"] for run in runs]),
        states=[
            dict(
                coordination=k[0],
                carbon=k[1],
                nitrogen=k[2],
                **summary([p.get(k, 0.0) for p in probabilities]),
            )
            for k in sorted(set().union(*probabilities))
        ],
        all_within_limits=all(r["equilibration"]["within_limits"] for r in runs)
        if "equilibration" in runs[0]
        else None,
    )


def equilibrium(spec, time, *, single=False):
    from chem_compute_md.time_statistics import aligned_times, elapsed_blocks

    grid = np.asarray(spec["time_ps"], float)
    if len(time) < 4 or not aligned_times(grid, time, single=single, atol=1e-6):
        raise ValueError(
            "thermodynamic time grid must match all retained raw frames (minimum four)"
        )
    from chem_compute_md.sampling_diagnostics import MIN_ROWS

    time = time - time[0]

    weighting = spec.get("weighting", "saved_frames")
    count = spec.get("elapsed_blocks")
    if weighting not in ("saved_frames", "elapsed_time") or (
        count is not None
        and (
            weighting != "elapsed_time"
            or type(count) is not int
            or not 2 <= count <= min(32, len(time) - 1)
        )
    ):
        raise ValueError(
            "thermodynamic elapsed_blocks requires elapsed_time and 2-32 observed blocks"
        )
    result = {
        "within_limits": True,
        "sufficient_samples": len(time) >= MIN_ROWS,
        "sampling_scope": "Minimum raw count only, no stationarity or independence test",
        "weighting": weighting,
    }
    if count is not None:
        boundaries = np.linspace(time[0], time[-1], count + 1)
        first = np.searchsorted(time, boundaries[:-1], side="right") - 1
        last = np.searchsorted(time, boundaries[1:], side="left")
        result["elapsed_blocks"] = dict(
            duration_ps=float(boundaries[1] - boundaries[0]),
            observations_per_block=(last - first).tolist(),
            uncertainty="SEM conditional on block independence; a held observation may cross block boundaries",
        )
    half = len(time) // 2
    for key, limits in (
        ("temperature_k", "temperature_limits"),
        ("pressure_bar", "pressure_limits"),
        ("potential_kj_mol", "potential_limits"),
    ):
        if key == "potential_kj_mol":
            if key not in spec and limits not in spec:
                continue
            if key not in spec or limits not in spec:
                raise ValueError("potential_kj_mol and potential_limits required together")
        v = np.asarray(spec[key], float)
        lo, hi, tol = spec[limits]
        if (
            v.shape != time.shape
            or not np.isfinite(v).all()
            or not np.isfinite([lo, hi, tol]).all()
            or lo > hi
            or tol < 0
            or (key == "temperature_k" and np.any(v <= 0))
        ):
            raise ValueError("invalid thermodynamic trace or limits")
        if weighting == "elapsed_time":
            halves = elapsed_blocks(time, v[:, None], 2).ravel()
            mean, drift = float(halves.mean()), float(halves[1] - halves[0])
        else:
            mean, drift = float(v.mean()), float(v[-half:].mean() - v[:half].mean())
        ok = bool(lo <= mean <= hi and abs(drift) <= tol)
        result[key] = dict(mean=mean, half_drift=drift, within_limits=ok, limits=[lo, hi, tol])
        if count is not None:
            blocks = elapsed_blocks(time, v[:, None], count).ravel()
            result[key]["block_sem"] = float(blocks.std(ddof=1) / np.sqrt(count))
        result["within_limits"] &= ok
    return result


def shell_membership(spec, x, cell, groups, surface, vectors):
    center = spec["center"]
    radius = spec["radius_nm"]
    if (
        center not in surface
        or not 0 < radius <= 0.5 / np.linalg.norm(np.linalg.inv(cell), axis=1).max()
    ):
        raise ValueError(
            "shell center must be a surface atom and radius within half the minimum cell height"
        )
    if not groups or sorted(surface + [i for g in groups for i in g]) != list(range(x.shape[1])):
        raise ValueError("complete nonoverlapping solvent partition required")
    return np.stack(
        [
            np.min(np.linalg.norm(vectors(x[:, g] - x[:, [center]], cell), axis=2), axis=1)
            <= radius
            for g in groups
        ],
        axis=1,
    )


def snapshot_shell(frame, spec, vectors):
    """Image each complete bonded group by its closest site to the declared center."""
    center = spec["center"]
    cell = np.asarray(frame["cell_nm"])
    limit = float(0.5 / np.linalg.norm(np.linalg.inv(cell), axis=0).max())
    radius = spec.get("radius_nm", limit)
    if not 0 < radius <= limit:
        raise ValueError("shell radius exceeds half the minimum cell height")
    groups = frame["whole_molecules"]
    ids = [i for g in groups for i in g["particle_ids"]]
    if center not in ids:
        raise ValueError("shell center must be a physical atom in the molecular partition")
    whole = np.concatenate([g["positions_nm"] for g in groups])
    origin = whole[ids.index(center)]
    offsets = vectors(whole - origin, cell)
    distances = np.linalg.norm(offsets, axis=1)
    kept = []
    members = []
    start = 0
    for index, group in enumerate(groups):
        stop = start + len(group["particle_ids"])
        near = start + int(distances[start:stop].argmin())
        if distances[near] <= radius:
            whole[start:stop] += origin + offsets[near] - whole[near]
            kept.extend(range(start, stop))
            members.append(
                dict(
                    source_molecule=index,
                    particle_ids=group["particle_ids"],
                    nearest_particle_id=ids[near],
                    distance_nm=float(distances[near]),
                )
            )
        start = stop
    kept.sort(key=ids.__getitem__)
    result = dict(
        center=center,
        radius_nm=radius,
        members=members,
        particle_ids=[ids[i] for i in kept],
        positions_nm=whole[kept].tolist(),
        scope="Finite cluster of whole molecules by nearest atom to center; no periodic environment.",
    )
    if "radius_nm" not in spec:
        result["radius_source"] = "half_minimum_cell_height"
    if all("symbols" in group for group in groups):
        symbols = [symbol for group in groups for symbol in group["symbols"]]
        result["symbols"] = [symbols[i] for i in kept]
    return result


def shell_summary(
    spec, x, cell, time, whole, groups, surface, carbon, nitrogen, vectors, eligible, block
):
    center, radius = spec["center"], spec["radius_nm"]
    ids = [group["atom_indices"] for group in groups]
    active = shell_membership(spec, x, cell, ids, surface, vectors)
    residence = []
    for g, present in zip(ids, active.T, strict=True):
        events = dynamics(present, time, 0)
        residence.append(
            dict(
                atom_indices=g,
                **{
                    k: v
                    for k, v in events.items()
                    if not isinstance(v, list) or k == "mean_complete_residence_bounds_ps"
                },
            )
        )
    changes = np.diff(active.astype(int), axis=0)
    counts = active.sum(axis=1)
    composition = np.array([[len(set(g) & set(carbon)), len(set(g) & set(nitrogen))] for g in ids])
    joint = active @ composition
    states = [tuple(row) for row in np.column_stack([counts, joint]).tolist()]
    frequencies = Counter(states)
    mode = frequencies.most_common(1)[0][0]
    chosen = min(
        (i for i, v in enumerate(states) if v == mode), key=lambda i: abs(i - (len(time) - 1) / 2)
    )
    selected = None
    if eligible:
        pos = whole[chosen].copy()
        keep = list(surface)
        for g, in_shell in zip(ids, active[chosen], strict=True):
            if not in_shell:
                continue
            offsets = vectors(pos[g] - pos[center], cell[chosen])
            nearest = int(np.linalg.norm(offsets, axis=1).argmin())
            pos[g] += pos[center] + offsets[nearest] - pos[g[nearest]]
            keep.extend(g)
        keep.sort()
        lookup = {atom: i for i, atom in enumerate(keep)}
        selected = dict(
            molecule_map=[
                dict(source_molecule=i, crop_indices=[lookup[atom] for atom in group])
                for i, group in enumerate(ids)
                if active[chosen, i]
            ],
            surface_indices=[lookup[atom] for atom in surface],
            nm_to_angstrom=10,
            frame=chosen,
            time_ps=float(time[chosen]),
            atom_indices=keep,
            xyz_nm=pos[keep].tolist(),
            cell_nm=cell[chosen].tolist(),
        )
    block_means = counts.reshape(-1, block).mean(axis=1)
    return dict(
        center=center,
        radius_nm=radius,
        coordination=counts.tolist(),
        joint_counts=joint.tolist(),
        definition="Whole molecules with any atom in radius. Counts are [C,N] in those molecules. Modal (coordination,C,N) per replica; ties use earliest state then closest to midpoint.",
        states=[
            dict(coordination=k[0], carbon=k[1], nitrogen=k[2], probability=v / len(time))
            for k, v in frequencies.items()
        ],
        mean_coordination=float(counts.mean()),
        coordination_block_sem=float(block_means.std(ddof=1) / np.sqrt(len(block_means))),
        entries=int((changes == 1).sum()),
        exits=int((changes == -1).sum()),
        residence=residence,
        representative=selected,
        elapsed_mean_coordination=float(np.average(counts[:-1], weights=np.diff(time))),
    )


def _nearest_oxygens(frame, by_oxygen, count, candidate):
    """Rank oxygens, not a water's closest site. Keep the whole oxygen image."""
    from .interface import _vectors

    crop = frame["shell"]
    positions = np.array(crop["positions_nm"], dtype=float)
    index = {i: j for j, i in enumerate(crop["particle_ids"])}
    origin = positions[index[crop["center"]]]
    cell = np.asarray(frame["cell_nm"])
    distance = {}
    if by_oxygen:
        delta = positions[[index[i] for i in by_oxygen]] - origin
        mic = _vectors(delta, cell)
        for i, raw, vector in zip(by_oxygen, delta, mic, strict=True):
            distance[i] = float(np.linalg.norm(vector))
            # The closest hydrogen may be in a different periodic image.
            positions[[index[j] for j in by_oxygen[i]["particle_ids"]]] += vector - raw
    ranked = sorted(
        (i for i in by_oxygen if distance[i] <= crop["radius_nm"]),
        key=lambda i: (distance[i], by_oxygen[i]["particle_ids"]),
    )
    candidate.update(
        selection="nearest_oxygen", requested_count=count, eligible_count=len(ranked),
        time_ps=frame["time_ps"], step=frame["step"],
        search_radius_nm=crop["radius_nm"],
        radius_source=crop.get("radius_source", "explicit"),
        ranking=[
            dict(oxygen_id=i, particle_ids=by_oxygen[i]["particle_ids"], oxygen_distance_nm=distance[i])
            for i in ranked[:count + 1]
        ],
        boundary_gap_nm=(
            distance[ranked[count]] - distance[ranked[count - 1]] if len(ranked) > count else None
        ),
    )
    return ranked[:count], positions.tolist()


def water_candidates(frames, request, sources, atoms):
    """Isolated center + nearest water or explicit whole waters; never infer state."""
    from ase.data import atomic_numbers

    pair = []
    count = request.get("nearest_oxygen_count")
    if count is not None and (
        type(count) is not int or count < 1 or "oxygen_ids" in request
        or {"fixed_oxygen_id", "frozen_monomers", "scan_changes"}.intersection(request)
    ):
        raise ValueError("nearest_oxygen_count needs a positive count without fixed oxygen IDs")
    explicit = request.get("oxygen_ids")
    if explicit is not None and (
        not explicit or len(set(explicit)) != len(explicit)
        or any(type(i) is not int or i < 0 for i in explicit)
        or {"fixed_oxygen_id", "frozen_monomers", "scan_changes"}.intersection(request)
    ):
        raise ValueError("water_cluster needs distinct oxygen IDs and its own cluster state")
    declared = request.get("symbols")
    if declared is not None and (
        len(declared) != atoms or not all(atomic_numbers.get(s) for s in declared)
    ):
        raise ValueError("nearest_water symbols must cover the topology in particle order")
    for frame in frames:
        crop = frame["shell"]
        ids = crop["particle_ids"]
        cluster = explicit is not None or count is not None
        positions = crop["positions_nm"]
        candidate = crop["water_cluster" if cluster else "nearest_water"] = {}
        segment = frame["source_segment"]
        source = (
            f"{sources[segment + 1]}:seed={frame['seed']}:segment={segment}:"
            f"frame={frame['source_frame']}:topology={sources[0]}"
        )
        if cluster:
            if explicit is not None:
                candidate["oxygen_ids"] = explicit
            candidate.update(
                source=source, center=crop["center"],
                scope="Finite cluster in center-relative images; no periodic environment.",
            )
        fixed = request.get("fixed_oxygen_id")
        if fixed is not None:
            candidate.update(selection="fixed_water", fixed_oxygen_id=fixed)
        labels = crop.get("symbols")
        if declared is not None:
            supplied = [declared[i] for i in ids]
            if labels is not None and labels != supplied:
                raise ValueError("nearest_water symbols conflict with verified OpenMM elements")
            labels = supplied
        if labels is None:
            candidate.update(status="needs_input", missing=["symbols"])
            continue
        elements = dict(zip(ids, labels, strict=True))
        center = crop["center"]
        central = next(g for g in crop["members"] if center in g["particle_ids"])
        waters = [
            g
            for g in crop["members"]
            if g is not central
            and sorted(elements[i] for i in g["particle_ids"]) == ["H", "H", "O"]
        ]
        if not cluster and (len(frames) == 2 or request.get("scan_changes")):
            pair.append({
                tuple(sorted(g["particle_ids"])): next(i for i in g["particle_ids"] if elements[i] == "O")
                for g in waters
            })
        # Pin only the dimer partner; turnover still sees every shell member.
        if fixed is not None:
            waters = [
                g for g in waters if fixed in g["particle_ids"] and elements[fixed] == "O"
            ]
            if not waters:
                candidate.update(status="requested_water_not_in_shell")
                continue
        if cluster:
            by_oxygen = {
                i: g for g in waters for i in g["particle_ids"] if elements[i] == "O"
            }
            targets = explicit
            if count is not None:
                targets, positions = _nearest_oxygens(frame, by_oxygen, count, candidate)
                if len(targets) < count:
                    candidate.update(status="insufficient_waters")
                    continue
                candidate["oxygen_ids"] = targets
            unmatched = [i for i in targets if i not in by_oxygen]
            if unmatched:
                candidate.update(status="unmatched_water_oxygen_ids", unmatched=unmatched)
                continue
            candidate["waters"] = [by_oxygen[i] for i in targets]
            neighbors = sorted(i for g in candidate["waters"] for i in g["particle_ids"])
        else:
            if not waters:
                candidate.update(status="no_water_in_radius")
                continue
            water = min(waters, key=lambda g: (g["distance_nm"], g["particle_ids"]))
            candidate["water"] = water
            neighbors = water["particle_ids"]
        keep = set(central["particle_ids"] + neighbors)
        selected = [i for i in ids if i in keep]
        required = ("charge", "spin", "equilibrated_after_ps")
        missing = [key for key in required if key not in request]
        candidate.update(
            status="needs_input" if missing else "candidate",
            missing=missing,
            element_source="verified_openmm" if "symbols" in crop else "caller_declared",
            particle_ids=selected,
        )
        sample = dict(
            time_ps=frame["time_ps"],
            step=frame["step"],
            joined_frame=frame["joined_frame"],
            cell=frame["cell_nm"],
            particle_ids=selected,
            symbols=[elements[i] for i in selected],
            positions=[p for i, p in zip(ids, positions, strict=True) if i in keep],
        )
        if missing or sample["time_ps"] < request["equilibrated_after_ps"]:
            candidate.update(length_unit="nm", frame=sample)
            if not missing:
                candidate["status"] = "before_window"
            continue
        candidate["handoff"] = dict(
            source=source,
            topology=frame["topology"],
            length_unit="nm",
            center=center,
            neighbors=neighbors,
            cutoff_angstrom=crop["radius_nm"] * 10,
            target="dft",
            pbc=[False] * 3,
            frames=[sample],
            frame_time_ps=sample["time_ps"],
            exports=["pyscf"],
            **{k: request[k] for k in required},
        )

        if cluster and "compare_prior" in request:
            candidate["prior_comparison"] = _compare_cluster(
                candidate["handoff"], request["compare_prior"]
            )
        if "frozen_monomers" in request:
            candidate["frozen_monomers"] = _frozen_monomers(
                candidate["handoff"], request["frozen_monomers"]
            )
    return pair


def _compare_cluster(current, request):
    """Compare finite geometries in their actual handoff images, not oxygen shells alone."""
    prior = request["handoff"]
    tolerance = request["tolerance_nm"]
    result = dict(
        tolerance_nm=tolerance,
        scope="Geometry screen only; not a calculation or energy match. Verify the original "
        "handoff, printed geometry, method, basis and log with chem_compute_campaign_plan_followups. "
        "Never attach old outputs to a changed fragment. Different sources do not prove identity.",
    )
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("compare_prior requires a finite nonnegative tolerance_nm")
    frames = prior.get("frames")
    source = prior.get("source")
    if (not isinstance(frames, list) or len(frames) != 1 or not isinstance(frames[0], dict)
            or not isinstance(source, str) or ":topology=" not in source
            or prior.get("length_unit") != "nm" or prior.get("pbc") != [False] * 3):
        return dict(result, status="invalid_prior_handoff")
    old, new = frames[0], current["frames"][0]
    result.update(
        same_source_frame=source == current["source"] and old.get("step") == new["step"]
        and old.get("time_ps") == new["time_ps"],
        same_topology_digest=source.rsplit(":topology=", 1)[1] == current["source"].rsplit(":topology=", 1)[1],
    )
    if not result["same_topology_digest"] or any(
        old.get(k) != new[k] for k in ("particle_ids", "symbols")
    ) or any(prior.get(k) != current[k] for k in ("center", "neighbors")):
        return dict(result, status="different_atom_mapping")
    if any(type(prior.get(k)) is not int or prior[k] != current[k] for k in ("charge", "spin")):
        return dict(result, status="electronic_state_mismatch")
    try:
        reference = np.asarray(old.get("positions"), dtype=float)
    except (TypeError, ValueError, OverflowError):
        return dict(result, status="invalid_prior_handoff")
    xyz = np.asarray(new["positions"], dtype=float)
    if reference.shape != xyz.shape or not np.isfinite(reference).all():
        return dict(result, status="invalid_prior_handoff")
    # Whole molecules have already been imaged by snapshot_shell / _nearest_oxygens.
    # Do not fold each atom independently here: that could hide a torn gas-phase input.
    center = new["particle_ids"].index(current["center"])
    with np.errstate(over="ignore", invalid="ignore"):
        delta = xyz - reference
        residual = np.linalg.norm(delta - delta[center], axis=1)
    if not np.isfinite(residual).all():
        return dict(result, status="invalid_prior_handoff")
    worst = int(residual.argmax())
    return dict(
        result, status="within_tolerance" if residual[worst] <= tolerance else "different_geometry",
        center_translation_nm=delta[center].tolist(),
        max_residual_nm=float(residual[worst]), max_residual_particle_id=new["particle_ids"][worst],
        max_hydrogen_residual_nm=float(residual[np.asarray(new["symbols"]) == "H"].max()),
        max_oxygen_residual_nm=float(residual[np.asarray(new["symbols"]) == "O"].max()),
    )


def _frozen_monomers(dimer, states):
    """Slice by global ID after imaging; preserve the exact dimer geometry and clock."""
    if states["center"]["charge"] + states["water"]["charge"] != dimer["charge"]:
        return dict(status="fragment_charge_mismatch")
    frame, = dimer["frames"]
    water = set(dimer["neighbors"])
    parts = {}
    for role in ("center", "water"):
        keep = [
            i for i, pid in enumerate(frame["particle_ids"])
            if (pid in water) == (role == "water")
        ]
        if len(keep) < 2:
            return dict(status="md_interface_requires_multiatom_center")
        part = frame | {
            key: [frame[key][i] for i in keep] for key in ("particle_ids", "symbols", "positions")
        }
        ids = part["particle_ids"]
        anchor = dimer["center"] if role == "center" else ids[part["symbols"].index("O")]
        parts[role] = dict(
            dimer, frames=[part], center=anchor, neighbors=[i for i in ids if i != anchor],
            charge=states[role]["charge"], spin=states[role]["spin"],
        )
    return dict(
        status="candidate", handoffs=parts,
        scope="Frozen isolated fragments. Compare E(AB)-E(A)-E(B) at the same model; "
              "no counterpoise correction, periodic environment or free energy.",
    )


def _shell_frame_ref(frame, sources):
    return dict(
        **{k: frame[k] for k in ("seed", "source_segment", "source_frame", "joined_frame", "step", "time_ps")},
        segment_sha256=sources[1 + frame["source_segment"]],
    )


def water_shell_change(frames, pair, sources, binding, vectors):
    """Compare two shell memberships from a single extraction, not nearest-site rankings."""
    order = sorted(range(2), key=lambda i: frames[i]["time_ps"])
    a, b = (frames[i] for i in order)
    center = a["shell"]["center"]
    change = dict(
        center=center, radius_nm=a["shell"]["radius_nm"], topology_sha256=sources[0],
        frames=[_shell_frame_ref(f, sources) for f in (a, b)],
    )
    if len(pair) != 2:
        return dict(change, status="needs_symbols")
    if a["time_ps"] == b["time_ps"]:
        return dict(change, status="same_observation")
    if a["seed"] != b["seed"] or (a["source_segment"] != b["source_segment"] and not binding):
        return dict(change, status="unverified_continuity",
                    scope="Matching atom numbers alone cannot establish identity across trajectories.")
    if binding:
        change["trajectory_sha256"] = binding["trajectory_sha256"]
    # joined_frame precedes discard/stride and follows restart deduplication.
    # Indices in the selected list cannot reveal a missed excursion.
    omitted = b["joined_frame"] - a["joined_frame"] - 1
    change["interval"] = dict(
        before_ps=a["time_ps"], after_ps=b["time_ps"], elapsed_ps=b["time_ps"] - a["time_ps"],
        unselected_frames=omitted,
        resolution="endpoints_only" if omitted else "adjacent_saved_frames",
    )
    before, after = (pair[i] for i in order)
    waters = before | after
    keys = sorted(waters)
    change.update(
        status="observed", entered=[], left=[], retained=[],
        turnover_frames=[
            dict(topology_sha256=sources[0], **{k: v for k, v in ref.items() if k != "step"})
            for ref in change["frames"]
        ],
        element_source="verified_openmm" if "symbols" in a["shell"] else "caller_declared",
        scope="Membership by any atom within radius; identity by fixed topology particle IDs. "
              "Minimum-image center-O distances include outside endpoints. "
              "Membership alone does not imply continuous residence, hydrogen bonds or independent samples.",
    )
    if not keys:
        return change
    oxygen = [waters[k] for k in keys]

    def distances(frame):
        xyz = np.asarray(frame["xyz_nm"])
        return np.linalg.norm(vectors(xyz[oxygen] - xyz[center], np.asarray(frame["cell_nm"])), axis=1)

    for key, start, end in zip(keys, distances(a), distances(b), strict=True):
        group = "entered" if key not in before else "left" if key not in after else "retained"
        change[group].append(dict(
            particle_ids=list(key), oxygen_id=waters[key],
            before_nm=float(start), after_nm=float(end), delta_nm=float(end - start),
        ))
    return change


def _rank_change(before, after):
    """Distance maps keyed by (whole particle tuple, oxygen ID)."""
    def closest(group):
        if not group:
            return None
        ids, oxygen = min(group, key=lambda key: (group[key], key[0]))
        return dict(oxygen_id=oxygen, particle_ids=list(ids), distance_nm=group[ids, oxygen])

    first, last = closest(before), closest(after)
    return dict(
        entered=sorted(o for _, o in after.keys() - before.keys()),
        left=sorted(o for _, o in before.keys() - after.keys()),
        nearest_before=first, nearest_after=last,
        rank_changed=bool(first and last and first["particle_ids"] != last["particle_ids"]),
    )


def water_shell_events(frames, groups, sources, binding, vectors):
    """Read only the selected endpoints; keep fixed partner handoffs out of the ranking."""
    result = dict(
        status="observed", center=frames[0]["shell"]["center"],
        radius_nm=frames[0]["shell"]["radius_nm"], changes=[], skipped=[],
        scope="Distinct selected frames in time order, not unsampled dynamics. Entered/left "
              "are oxygen IDs. Each metric defines both membership and rank within radius. "
              "Rank changes require two nonempty shells; ties by first global particle ID.",
    )
    if len(groups) != len(frames):
        return dict(result, status="needs_symbols")
    if binding:
        result["trajectory_sha256"] = binding["trajectory_sha256"]
    unique = {f["joined_frame"]: i for i, f in enumerate(frames)}
    ordered = [unique[k] for k in sorted(unique)]
    result["observations"] = len(ordered)
    if len(ordered) < 2:
        return dict(result, status="insufficient_distinct_frames")
    sampling = result["sampling"] = dict(
        adjacent_saved_frames=0, endpoints_only=0, unselected_frames=0,
        scope="Compared intervals only. Equal endpoints do not imply uninterrupted residence; "
              "even adjacent saved frames cannot resolve faster events.",
    )
    durations = []
    for i, j in pairwise(ordered):
        change = water_shell_change(
            [frames[i], frames[j]], [groups[i], groups[j]], sources, binding, vectors
        )
        if change["status"] != "observed":
            result["status"] = "incomplete"
            result["skipped"].append(dict(frames=change["frames"], reason=change["status"]))
            continue
        interval = change["interval"]
        durations.append(interval["elapsed_ps"])
        sampling[interval["resolution"]] += 1
        sampling["unselected_frames"] += interval["unselected_frames"]
        if interval["unselected_frames"]:
            sampling.setdefault("first_endpoints_only", interval)
        rows = change["entered"] + change["left"] + change["retained"]
        atoms, oxygens = [], []
        for index, key in ((i, "before_nm"), (j, "after_nm")):
            distances = {
                tuple(sorted(m["particle_ids"])): m["distance_nm"]
                for m in frames[index]["shell"]["members"]
            }
            atoms.append({(ids, o): distances[ids] for ids, o in groups[index].items()})
            oxygens.append({
                (tuple(row["particle_ids"]), row["oxygen_id"]): row[key]
                for row in rows if row[key] <= result["radius_nm"]
            })
        metrics = dict(any_atom=_rank_change(*atoms), oxygen=_rank_change(*oxygens))
        if any(v["entered"] or v["left"] or v["rank_changed"] for v in metrics.values()):
            result["changes"].append(dict(
                turnover_frames=change["turnover_frames"], interval=interval, **metrics,
            ))
    if durations:
        sampling.update(min_interval_ps=min(durations), max_interval_ps=max(durations))
    return result


def _shell_triples(ordered, spec, symbols, vectors, *, measure):
    from chem_compute_md.hbond_dynamics import bond_present, validate_bonds

    validate_bonds(spec)
    xyz = np.asarray([f["xyz_nm"] for f in ordered])
    cells = np.asarray([f["cell_nm"] for f in ordered])
    owners = {
        i: k for k, group in enumerate(ordered[0]["whole_molecules"]) for i in group["particle_ids"]
    }
    for triple in spec["triples"]:
        if len(set(triple)) != 3 or any(i not in owners for i in triple):
            raise ValueError("shell hbonds requires distinct physical D-H-A topology indices")
        donor, h, acceptor = triple
        if owners[donor] != owners[h] or symbols[h] != "H" or "H" in (symbols[donor], symbols[acceptor]):
            raise ValueError("shell hbonds requires H in the donor molecule and non-H donor/acceptor")
        row = dict(triple=triple)
        present = bond_present(xyz, cells, triple, spec, vectors, measurements=row if measure else None)
        row["present"] = present.tolist()
        yield row, present


def shell_hydrogen_geometry(frames, spec, symbols, vectors, sources):
    """Use exactly the distinct observations compared by water_shell_events."""
    from chem_compute_md.hbond_dynamics import geometry

    unique = {f["joined_frame"]: f for f in frames}
    ordered = [unique[k] for k in sorted(unique)]
    return dict(
        geometry=geometry(spec),
        topology_sha256=sources[0],
        frames=[_shell_frame_ref(f, sources) for f in ordered],
        triples=[row for row, _ in _shell_triples(ordered, spec, symbols, vectors, measure=True)],
        scope="Fixed D-H-A indices even outside the shell. D-A (nm) and D-H-A (degrees) use "
              "the same H-centered images; nearest-water ranking is separate. Saved observations only.",
    )


def annotate_shell_bonds(change, frames, spec, symbols, vectors):
    """Evaluate declared triples on the same raw endpoints as the shell comparison."""
    from chem_compute_md.hbond_dynamics import geometry, network_counts

    ordered = sorted(frames, key=lambda f: f["time_ps"])
    contacts = {}
    triples = []
    for row, present in _shell_triples(ordered, spec, symbols, vectors, measure=False):
        triples.append(row)
        donor, _, acceptor = row["triple"]
        edge = tuple(sorted((donor, acceptor)))
        contacts[edge] = contacts.get(edge, False) | present

    degree = {}
    for edge, present in contacts.items():
        for atom in edge:
            degree.setdefault(atom, np.zeros(2, dtype=int))[:] += present
    change["hydrogen_network"] = dict(
        geometry=geometry(spec),
        triples=triples,
        edges_per_frame=network_counts(contacts, 2)[:, 0].tolist(),
        scope="Before/after in frame order. Unique undirected D-A edges over supplied triples only, "
              "including partners outside the shell. Water counts are incident edges, not additive. "
              "No tested triple for an oxygen means unknown, not zero. No inference between endpoints.",
    )
    for group in ("entered", "left", "retained"):
        for water in change[group]:
            counts = degree.get(water["oxygen_id"])
            water["hbond_edges"] = None if counts is None else dict(
                before=int(counts[0]), after=int(counts[1]), delta=int(counts[1] - counts[0])
            )


def fixed_molecule(frames, request, sources, binding, symbols, element_source):
    """Select the declared bonded group containing one global ID, never a nearest site."""
    center = request["center"]
    rows = []
    ids = None
    trusted = element_source in {"caller_declared", "verified_openmm"}
    for f in frames:
        group = next((g for g in f["whole_molecules"] if center in g["particle_ids"]), None)
        if group is None or (ids is not None and group["particle_ids"] != ids):
            raise ValueError("fixed_molecule requires the same declared group for the center")
        ids = group["particle_ids"]
        segment = f["source_segment"]
        source = (
            f"{sources[segment + 1]}:seed={f['seed']}:segment={segment}:"
            f"frame={f['source_frame']}:topology={sources[0]}"
        )
        if binding:
            source += ":trajectory=" + binding["trajectory_sha256"]
        sample = dict(
            time_ps=f["time_ps"], joined_frame=f["joined_frame"], step=f["step"],
            particle_ids=ids, positions=group["positions_nm"], cell=f["cell_nm"],
        )
        if trusted:
            sample["symbols"] = [symbols[i] for i in ids]
        rows.append(dict(source=source, topology=f["topology"], frame=sample))
    result = dict(
        center=center, particle_ids=ids, length_unit="nm", element_source=element_source,
        samples=rows, scope="Isolated bonded images in extract order. Not nearest water, "
        "independent samples, electronic-state inference or a passing source gate.",
    )
    if not rows or len(ids) < 2:
        return dict(result, status="no_multiatom_extract")
    if len({f["source_segment"] for f in frames}) > 1 and not binding:
        return dict(result, status="unverified_continuity")
    keys = ("charge", "spin", "equilibrated_after_ps", "cutoff_angstrom")
    missing = [k for k in keys if k not in request]
    if not trusted:
        missing.append("topology_symbols")
    if missing:
        return dict(result, status="needs_input", missing=missing)
    if any(f["time_ps"] < request["equilibrated_after_ps"] for f in frames):
        return dict(result, status="before_window")
    if len({f["joined_frame"] for f in frames}) != len(frames):
        return dict(result, status="repeated_frame")
    items = []
    for row in rows:
        sample = row["frame"]
        handoff = dict(
            source=row["source"], topology=row["topology"], center=center,
            neighbors=[i for i in ids if i != center], length_unit="nm", pbc=[False] * 3,
            frames=[sample], frame_time_ps=sample["time_ps"], target="dft", exports=["pyscf"],
            **{k: request[k] for k in keys},
        )
        items.append(dict(
            task_family="md_interface", task_id=f"center-{center}-frame-{sample['joined_frame']}",
            handoff=handoff,
        ))
    result["batch"] = dict(
        task_family="bridge_batch", items=items, detail_ids=[item["task_id"] for item in items]
    )
    return dict(result, status="candidate")


def scan_water_neighbors(frames, query, centers, symbols, source, hashes, vectors):
    """Shortlist observed O-O membership changes without materializing a distance matrix."""
    from scipy.spatial import cKDTree

    radius, limit = query["radius_nm"], query.get("limit", 5)
    if not np.isfinite(radius) or radius <= 0 or not 1 <= limit <= 10:
        raise ValueError("water_neighbor_scan requires a positive radius and limit 1 to 10")
    if source not in ("verified_openmm", "caller_declared"):
        raise ValueError("water_neighbor_scan requires verified OpenMM elements or topology_symbols")
    ends = [*centers.offsets[1:], len(centers.indices)]
    groups = [tuple(sorted(centers.indices[i:j])) for i, j in zip(centers.offsets, ends, strict=True)]
    waters = [
        (ids, next(i for i in ids if symbols[i] == "O"))
        for ids in groups if sorted(symbols[i] for i in ids) == ["H", "H", "O"]
    ]
    if len(waters) < 2:
        raise ValueError("water_neighbor_scan requires at least two complete H2O molecules")

    def neighbors(frame):
        cell = np.asarray(frame["cell_nm"])
        inverse = np.linalg.inv(cell)
        if radius > 0.5 / np.linalg.norm(inverse, axis=0).max():
            raise ValueError("shell radius exceeds half the minimum cell height")
        xyz = np.asarray(frame["xyz_nm"])[[o for _, o in waters]]
        # Fractional periodic tree gives a superset even in a skew cell. Bound
        # candidate storage before allocating edges, then apply the usual MIC.
        wrapped = (xyz @ inverse) % 1
        wrapped[wrapped == 1] = 0  # negative roundoff may wrap to exactly one
        tree = cKDTree(wrapped, boxsize=1)
        reach = radius * np.linalg.norm(inverse, ord=2) + 1e-12
        if tree.count_neighbors(tree, reach) > 500000:
            raise ValueError("water_neighbor_scan exceeds bounded periodic candidate pairs")
        pairs = tree.query_pairs(reach, output_type="ndarray")
        graph = [{} for _ in waters]
        if pairs.size:
            delta = vectors(xyz[pairs[:, 0]] - xyz[pairs[:, 1]], cell)
            for (i, j), distance in zip(pairs, np.linalg.norm(delta, axis=1), strict=True):
                if distance <= radius:
                    graph[i][waters[j]] = graph[j][waters[i]] = float(distance)
        return graph

    def ref(frame):
        return dict(
            **{k: frame[k] for k in ("seed", "source_segment", "source_frame", "joined_frame", "time_ps")},
            segment_sha256=hashes[1 + frame["source_segment"]], topology_sha256=hashes[0],
        )

    changed, ranked = {}, set()
    previous = neighbors(frames[0])
    for a, b in pairwise(frames):
        current = neighbors(b)
        for (_, oxygen), before, after in zip(waters, previous, current, strict=True):
            event = _rank_change(before, after)
            if event["rank_changed"]:
                ranked.add(oxygen)
            if not event["entered"] and not event["left"]:
                continue
            row = changed.setdefault(oxygen, dict(center=oxygen, changed_intervals=0, examples=[]))
            row["changed_intervals"] += 1
            if len(row["examples"]) < 2:
                row["examples"].append(dict(
                    turnover_frames=[ref(a), ref(b)], oxygen=event,
                    unselected_frames=b["joined_frame"] - a["joined_frame"] - 1,
                ))
        previous = current
    selected = sorted(changed.values(), key=lambda row: (-row["changed_intervals"], row["center"]))
    return dict(
        status="observed" if len(frames) >= 2 else "insufficient_frames",
        radius_nm=radius, element_source=source, waters=len(waters), observations=len(frames),
        time_range_ps=[frames[0]["time_ps"], frames[-1]["time_ps"]],
        changed_centers=len(changed), rank_only_centers=len(ranked.difference(changed)),
        candidates=selected[:limit],
        scope="O-O minimum image <= radius. Ranked by number of changed membership intervals, "
              "then global oxygen ID. First two examples per center. Nearest rank alone is not "
              "membership change. Only selected endpoints observed; no residence time or cause.",
    )
