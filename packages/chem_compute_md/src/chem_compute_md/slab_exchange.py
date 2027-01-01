"""Fixed primary-cell slab observations on bounded XTC/TRR indexed reads."""

import numpy as np


def observe_slab(frames, query, centers, hashes, stride, vectors):
    axis = ("x", "y", "z").index(query["axis"])
    low, high = query["bounds_nm"]
    basis = query["basis"]
    atoms = query.get("atom_indices", [])
    if basis not in ("atom", "molecule_marker", "molecular_com"):
        raise ValueError("unknown slab basis")
    if basis == "molecular_com":
        if "atom_indices" in query:
            raise ValueError("molecular_com uses all declared molecules, not atom_indices")
    elif (
        not atoms
        or len(set(atoms)) != len(atoms)
        or min(atoms) < 0
        or max(atoms) >= len(frames[0]["xyz_nm"])
    ):
        raise ValueError("provide distinct in-range slab atom_indices")
    groups = [[i] for i in atoms]
    if basis != "atom":
        if centers is None:
            raise ValueError("declare bonded molecules and masses for molecular slab observations")
        ends = [*centers.offsets[1:], len(centers.indices)]
        groups = [centers.indices[i:j] for i, j in zip(centers.offsets, ends, strict=True)]
        if basis == "molecule_marker":
            owner = {i: j for j, group in enumerate(groups) for i in group}
            if len(atoms) != len(groups) or {owner.get(i) for i in atoms} != set(
                range(len(groups))
            ):
                raise ValueError("provide exactly one marker per declared molecule")
            groups = [groups[owner[i]] for i in atoms]

    def source(f):
        return dict(
            **{
                k: f[k]
                for k in ("seed", "source_segment", "source_frame", "joined_frame", "time_ps")
            },
            segment_sha256=hashes[1 + f["source_segment"]],
            topology_sha256=hashes[0],
        )

    def occupants(mask):
        return [groups[i] for i in np.flatnonzero(mask)]

    cells = np.asarray([f["cell_nm"] for f in frames])
    lengths = np.diagonal(cells, axis1=1, axis2=2)
    if (lengths <= 0).any() or not np.allclose(cells, lengths[:, :, None] * np.eye(3)):
        raise ValueError("fixed slab requires positive axis-aligned orthorhombic cells")
    if not 0 <= low < high <= lengths[:, axis].min():
        raise ValueError("slab bounds_nm must lie within every selected box")
    xyz = np.asarray([f["xyz_nm"] for f in frames])
    if basis == "molecular_com":
        xyz = centers.sample(xyz[:, centers.indices], cells, vectors)
    else:
        xyz = xyz[:, atoms]
    coordinate = xyz[:, :, axis] % lengths[:, axis, None]
    mask = (coordinate >= low) & (coordinate < high)
    changed = np.flatnonzero((mask[1:] != mask[:-1]).any(axis=1))
    changes = []
    for i in changed[:100]:
        before, after = mask[i], mask[i + 1]
        directions = dict(entered=occupants(after & ~before), left=occupants(before & ~after))
        pair = [source(frames[i]), source(frames[i + 1])]
        if basis != "atom":
            event = dict(
                **query,
                **directions,
                joined_frames=[ref["joined_frame"] for ref in pair],
                times_ps=[ref["time_ps"] for ref in pair],
            )
            for ref in pair:
                ref["slab_event"] = event
        changes.append(dict(**directions, turnover_frames=pair))
    return dict(
        **query,
        stride=stride,
        observations=len(frames),
        skipped_saved_frames_per_interval=stride - 1,
        between_observations="unknown",
        observed_range_ps=[frames[0]["time_ps"], frames[-1]["time_ps"]],
        initial=occupants(mask[0]),
        final=occupants(mask[-1]),
        changed_intervals=len(changed),
        omitted_intervals=len(changed) - len(changes),
        changes=changes,
        limitations=(
            "Global particle IDs grouped by observed site. Wrapped primary-cell [low,high) nm. "
            "Only adjacent retained endpoints compared; intermediate membership, exact crossing "
            "times and residence lifetimes unknown. Initial and final observations are censored."
        ),
    )


def molecule_selection(request, frames, group, definition):
    """Match an ordered group, then check occupancy on each available source endpoint."""
    if request.get("role") == "reference":
        return dict(selection_role="reference")
    events = [ref.get("slab_event") for ref in request["sources"]]
    if not any(events):
        return dict(selection_role="explicit_group_unverified_event")
    event = events[0]
    if not event or any(e != event for e in events):
        raise ValueError("copy turnover_frames from a single slab event")
    ids = request["particle_ids"]
    roles = [key for key in ("entered", "left") if ids in event[key]]
    if len(roles) != 1:
        raise ValueError(
            "snapshot_molecule_ids not in slab event; select an entered or left group, "
            "or set snapshot_molecule_role=reference for a separate comparison"
        )
    role = roles[0]
    axis = ("x", "y", "z").index(event["axis"])
    low, high = event["bounds_nm"]
    marker = None
    if event["basis"] == "molecule_marker":
        markers = set(ids).intersection(event.get("atom_indices", []))
        if len(markers) != 1:
            raise ValueError("need one slab marker for the selected group")
        marker = markers.pop()
    endpoints = list(zip(event["joined_frames"], event["times_ps"], strict=True))
    selected = [(f["joined_frame"], f["time_ps"]) for f in frames]
    if not (endpoints[0][0] < endpoints[1][0] and endpoints[0][1] < endpoints[1][1]) or (
        selected != endpoints and not (len(selected) == 1 and selected[0] in endpoints)
    ):
        raise ValueError("slab event requires the original ordered endpoint(s)")
    for frame, endpoint in zip(frames, selected, strict=True):
        cell = np.asarray(frame["cell_nm"])
        length = cell[axis, axis]
        if not np.allclose(cell, np.diag(np.diag(cell))) or not 0 <= low < high <= length:
            raise ValueError("invalid slab event box or bounds")
        if marker is None:
            pos = np.asarray(frame["whole_molecules"][group]["positions_nm"])
            weights = np.asarray(definition["masses_da"], dtype=float)
            coordinate = np.sum(pos[:, axis] * (weights / weights.sum()))
        else:
            coordinate = frame["xyz_nm"][marker][axis]
        inside = low <= coordinate % length < high
        if inside != ((role == "entered") == (endpoint == endpoints[1])):
            raise ValueError("slab event membership disagrees with the extracted coordinates")
    return dict(
        selection_role=role,
        slab_axis=event["axis"],
        slab_bounds_nm=event["bounds_nm"],
        slab_basis=event["basis"],
        event_times_ps=event["times_ps"],
        checked_endpoints=len(selected),
        **({"marker_id": marker} if marker is not None else {}),
    )
