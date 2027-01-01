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
        changes.append(
            dict(
                entered=occupants(after & ~before),
                left=occupants(before & ~after),
                turnover_frames=[source(frames[i]), source(frames[i + 1])],
            )
        )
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
