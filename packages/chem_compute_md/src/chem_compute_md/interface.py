"""Planar electrode observables for right-handed row-vector cells, nm and ps."""

from pathlib import Path

import numpy as np


def _mic(d, box):
    return d - box * np.rint(d / box)


def _vectors(d, cell):
    from ase.geometry import find_mic

    if cell.ndim == 3:
        return np.stack([_vectors(v, c) for v, c in zip(d, cell, strict=True)])
    if np.array_equal(cell, np.diag(cell.diagonal())):
        return _mic(d, cell.diagonal())
    return find_mic(d.reshape(-1, 3), cell)[0].reshape(d.shape)


def _unwrap(x, cell):
    """Integrate nearest-image fractional increments in the arrival cell."""
    inverse = np.linalg.inv(cell)
    frac = x @ inverse
    steps = _vectors(np.diff(frac, axis=0) @ cell[1:], cell[1:])
    disp = np.concatenate([np.zeros_like(x[:1]), steps.cumsum(axis=0)])
    unfolded = np.concatenate([frac[:1], frac[:1] + (steps @ inverse[1:]).cumsum(axis=0)]) @ cell
    return disp, unfolded


def _bins(edges, limit):
    e = np.asarray(edges, float)
    if (
        e.ndim != 1
        or len(e) < 2
        or not np.isfinite(e).all()
        or np.any(np.diff(e) <= 0)
        or np.abs(e).max() > limit
    ):
        raise ValueError("require increasing finite edges within half the shortest periodic length")
    return e


def _profile(z, edges, area, block):
    counts = np.array([np.histogram(row, edges)[0] for row in z])
    density = counts / (area[:, None] * np.diff(edges))
    blocks = density.reshape(-1, block, len(edges) - 1).mean(axis=1) / 0.602214076
    inside = (z >= edges[0]) & (z <= edges[-1])
    alive = np.logical_and.accumulate(inside, axis=0).sum(axis=1)
    return dict(
        number_nm3=density.mean(axis=0).tolist(),
        mol_L=blocks.mean(axis=0).tolist(),
        block_sem_mol_L=(blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))).tolist(),
        block_means_mol_L=blocks.tolist(),
        half_drift_mol_L=(
            blocks[-(len(blocks) // 2) :].mean(axis=0) - blocks[: len(blocks) // 2].mean(axis=0)
        ).tolist(),
        continuous_survival=(alive / alive[0]).tolist() if alive[0] else None,
    )


def _molecules(specs, x, cell, unfolded, stride):
    import networkx as nx

    whole = unfolded.copy()
    used = set()
    results = []
    for spec in specs:
        graph = nx.Graph()
        graph.add_edges_from(spec["bonds"])
        ids = sorted(graph)
        masses = np.asarray(spec["masses_da"], float)
        if (
            not ids
            or ids[0] < 0
            or ids[-1] >= x.shape[1]
            or used.intersection(ids)
            or not nx.is_connected(graph)
            or nx.number_of_selfloops(graph)
            or masses.shape != (len(ids),)
            or not np.isfinite(masses).all()
            or np.any(masses <= 0)
        ):
            raise ValueError(
                "require disjoint connected molecules with positive masses in sorted index order"
            )
        used.update(ids)
        for a, b in nx.bfs_edges(graph, ids[0]):
            whole[:, b] = whole[:, a] + _vectors(x[:, b] - x[:, a], cell)
        for a, b in graph.edges:
            if not np.allclose(
                whole[:, b] - whole[:, a], _vectors(x[:, b] - x[:, a], cell), atol=1e-6
            ):
                raise ValueError("inconsistent periodic bond cycle")
        com = np.average(whole[:, ids], axis=1, weights=masses)
        disp, lab = _unwrap(com[:, None], cell)
        results.append(
            dict(
                atom_indices=ids,
                com_nm=lab[::stride, 0].tolist(),
                nonaffine_msd_nm2=(disp[::stride, 0] ** 2).sum(axis=1).tolist(),
                lab_msd_nm2=((lab[::stride, 0] - lab[0, 0]) ** 2).sum(axis=1).tolist(),
            )
        )
    return results, whole[::stride]


def analyze_frames(
    *,
    times_ps,
    boxes_nm,
    xyz_nm,
    surface,
    carbon,
    nitrogen,
    edges_nm,
    block_frames,
    orientation=None,
    rdf_edges_nm=None,
    alignment=None,
    hbonds=None,
    extract=None,
    max_lag_frames=None,
    stride=1,
    molecules=None,
):
    t, box, x = [np.asarray(a, float) for a in (times_ps, boxes_nm, xyz_nm)]
    n = len(t)
    if box.shape == (n, 3):
        if np.any(box <= 0):
            raise ValueError("positive box lengths required")
        box = box[:, :, None] * np.eye(3)
    if (
        t.shape != (n,)
        or x.ndim != 3
        or x.shape[0] != n
        or x.shape[2] != 3
        or box.shape != (n, 3, 3)
        or not all(np.isfinite(a).all() for a in (x, t, box))
        or np.any(np.linalg.det(box) <= 0)
    ):
        raise ValueError("invalid trajectory shapes, values or cell")
    if stride < 1 or n < 2:
        raise ValueError("require positive stride and multiple frames")
    if np.any(np.diff(t) <= 0) or not np.allclose(
        t - t[0],
        np.arange(n) * (t[-1] - t[0]) / (n - 1),
        rtol=0,
        atol=max(1e-7, 2 * float(np.spacing(np.float32(abs(t).max())))),
    ):
        raise ValueError("require uniformly increasing frame times")
    fixed = np.array_equal(box, np.broadcast_to(box[0], box.shape))
    disp, unfolded = _unwrap(x, box)
    molecular, continuous = (
        _molecules(molecules, x, box, unfolded, stride) if molecules else ([], unfolded[::stride])
    )
    disp, unfolded = disp[::stride], unfolded[::stride]
    hlag = (hbonds or {}).get("dynamics_max_lag_frames")
    if hlag is not None:
        if (
            type(hlag) is not int
            or not 1 <= hlag < n
            or n * len(hbonds["triples"]) * (hlag + 1) > 100_000_000
        ):
            raise ValueError(
                "require a positive hydrogen bond lag below saved frame count and at most 100 million origin comparisons"
            )
        ht, hbox, hx = t, box, x
    t, box, x = t[::stride], box[::stride], x[::stride]
    n = len(t)
    if block_frames < 1 or n < 2 * block_frames or n % block_frames:
        raise ValueError("need at least two complete equal blocks")

    def indices(ids):
        if (
            not ids
            or any(type(i) is not int or not 0 <= i < x.shape[1] for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("expected unique zero-based atom indices")
        return ids

    mobile = indices(indices(carbon) + indices(nitrogen))
    indices(indices(surface) + mobile)
    area_vector = np.cross(box[:, 0], box[:, 1])
    area = np.linalg.norm(area_vector, axis=1)
    normal = area_vector / area[:, None]
    volume = np.linalg.det(box)
    period = (volume / area)[:, None]
    edges = _bins(edges_nm, period.min() / 2)
    projected = np.einsum("faj,fj->fa", x, normal)
    anchor = projected[:, surface[:1]]
    plane = _mic(projected[:, surface] - anchor, period)
    if np.any(np.ptp(plane, axis=1) >= period[:, 0] / 2):
        raise ValueError("select one compact surface layer")
    z = _mic(projected - anchor - plane.mean(axis=1, keepdims=True), period)
    result = dict(
        frames=n,
        molecules=molecular,
        normals=normal.tolist(),
        area_nm2=area.tolist(),
        height_nm=period.ravel().tolist(),
        bin_volumes_nm3=(area[:, None] * np.diff(edges)).tolist(),
        lab_msd_nm2=((unfolded[:, mobile] - unfolded[0, mobile]) ** 2)
        .sum(axis=2)
        .mean(axis=1)
        .tolist(),
        nonaffine_msd_nm2=(disp[:, mobile] ** 2).sum(axis=2).mean(axis=1).tolist(),
        time_ps=t.tolist(),
        lag_ps=(t - t[0]).tolist(),
        edges_nm=edges.tolist(),
        blocks=n // block_frames,
        C=_profile(z[:, carbon], edges, area, block_frames),
        N=_profile(z[:, nitrogen], edges, area, block_frames),
        scientific_qualification_passed=False,
        limitations=[
            "Atomic molarity along a cross b. Laboratory MSD includes cell motion; nonaffine MSD integrates minimum-image increments after mapping the preceding frame into the current cell. Assumes continuous lattice basis.",
            "Block SEM assumes independent blocks. continuous_survival and mobile_msd_nm2 use first origin",
            "Unwrapping assumes sub-half-box displacements. Check drift and sampling before diffusion fits",
        ],
    )
    if fixed:
        result["mobile_msd_nm2"] = (disp[:, mobile] ** 2).sum(axis=2).mean(axis=1).tolist()
    else:
        result["limitations"].append(
            "Variable box: lateral MSD uses nonaffine displacement relative to the origin plane. No diffusion qualification."
        )
    if max_lag_frames is not None:
        if not 1 <= max_lag_frames < n or n * len(mobile) * max_lag_frames > 100_000_000:
            raise ValueError("invalid lag or excessive origin count")
        result["origin_lags_ps"] = result["lag_ps"][: max_lag_frames + 1]
        for label, ids in (("C", carbon), ("N", nitrogen)):
            inside = (z[:, ids] >= edges[0]) & (z[:, ids] <= edges[-1])
            alive = inside.copy()
            survival = []
            origins = []
            msd = []
            xy = disp[:, ids]
            for lag in range(max_lag_frames + 1):
                if lag:
                    alive = alive[:-1] & inside[lag:]
                count = int(inside[: n - lag].sum())
                origins.append(count)
                survival.append(float(alive.sum() / count) if count else None)
                delta = xy[lag:] - xy[: n - lag]
                msd.append(
                    float((np.cross(delta, normal[: n - lag, None]) ** 2).sum(axis=2).mean())
                )
            result[label].update(survival_all_origins=survival, occupied_origins=origins)
            result[label]["lateral_msd_nm2"] = msd
    if orientation:
        a, b = zip(*(indices(pair) for pair in orientation), strict=True)
        v = _vectors(x[:, b] - x[:, a], box)
        norms = np.linalg.norm(v, axis=2)
        if np.any(norms == 0):
            raise ValueError("zero orientation vector")
        counts = np.histogram(z[:, a], edges)[0]
        sums = np.histogram(z[:, a], edges, weights=np.einsum("faj,fj->fa", v, normal) / norms)[0]
        result["orientation_cos_normal"] = [
            float(s / c) if c else None for s, c in zip(sums, counts, strict=True)
        ]
        if np.allclose(normal, [0, 0, 1]):
            result["orientation_cos_z"] = result["orientation_cos_normal"]
    if rdf_edges_nm is not None:
        r = _bins(rdf_edges_nm, 0.5 / np.linalg.norm(np.linalg.inv(box), axis=1).max())
        if r[0] != 0:
            raise ValueError("RDF must start at zero")
        hist = np.zeros(len(r) - 1)
        for frame, cell in zip(x, box, strict=True):
            for atom in carbon:
                distances = np.linalg.norm(_vectors(frame[nitrogen] - frame[atom], cell), axis=1)
                hist += np.histogram(distances, r)[0]
        ideal = 4 * np.pi / 3 * np.diff(r**3) * len(carbon) * len(nitrogen) * np.sum(1 / volume)
        result["CN"] = dict(
            edges_nm=r.tolist(),
            rdf=(hist / ideal).tolist(),
            coordination=(hist.cumsum() / (n * len(carbon))).tolist(),
            normalization="all pairs, full cell ideal gas, no slab/exclusion correction",
        )
    if alignment:
        from scipy.spatial.transform import Rotation

        ids = indices(alignment)
        whole = _vectors(x[:, ids] - x[:, ids[:1]], box)
        centered = whole - whole.mean(axis=1, keepdims=True)
        if np.any(np.linalg.matrix_rank(centered) < 2):
            raise ValueError("alignment needs noncollinear atoms")
        fitted = np.array(
            [Rotation.align_vectors(centered[0], row)[0].apply(row) for row in centered]
        )
        result["aligned"] = dict(
            indices=ids,
            rmsd_nm=np.sqrt(((fitted - fitted[0]) ** 2).sum(axis=2).mean(axis=1)).tolist(),
            rmsf_nm=np.sqrt(fitted.var(axis=0).sum(axis=1)).tolist(),
        )
    if hbonds:
        import networkx as nx

        contacts = {}
        if hlag is None:
            hx, hbox = x, box
        else:
            from chem_compute_md.hbond_dynamics import dynamics

            result["hydrogen_dynamics"] = dict(
                lag_ps=(ht[: hlag + 1] - ht[0]).tolist(),
                saved_frame_interval_ps=float((ht[-1] - ht[0]) / (len(ht) - 1)),
                frames=len(ht),
                definition="All post-discard saved frames before stride. Conditional on an occupied origin with observed endpoint. Continuous requires all intervening frames; intermittent permits rebindings. Residence uses first occupied to first absent time for complete events only. Censored events excluded; short events may be unresolved.",
            )
        result["hydrogen_bonds"] = []
        for donor, h, acceptor in map(indices, hbonds["triples"]):
            dh = _vectors(hx[:, donor] - hx[:, h], hbox)
            ah = _vectors(hx[:, acceptor] - hx[:, h], hbox)
            scale = np.linalg.norm(dh, axis=1) * np.linalg.norm(ah, axis=1)
            if np.any(scale == 0):
                raise ValueError("zero bond length")
            cosine = (dh * ah).sum(axis=1) / scale
            present = (cosine <= np.cos(np.deg2rad(hbonds["min_angle_deg"]))) & (
                np.linalg.norm(_vectors(hx[:, donor] - hx[:, acceptor], hbox), axis=1)
                <= hbonds["max_da_nm"]
            )
            edge = tuple(sorted((donor, acceptor)))
            details = {}
            if hlag is not None:
                details["dynamics"] = dynamics(present, ht, hlag)
                present = present[::stride]
            contacts[edge] = contacts.get(edge, False) | present
            result["hydrogen_bonds"].append(
                dict(
                    donor=donor,
                    hydrogen=h,
                    acceptor=acceptor,
                    occupancy=float(present.mean()),
                    **details,
                )
            )
        largest = []
        edge_counts = []
        for i in range(n):
            graph = nx.Graph()
            graph.add_edges_from(edge for edge, mask in contacts.items() if mask[i])
            largest.append(max(map(len, nx.connected_components(graph)), default=0))
            edge_counts.append(graph.number_of_edges())
        result["hydrogen_network"] = dict(
            largest_component=largest,
            edges_per_frame=edge_counts,
            definition="Undirected donor-acceptor atom graph over supplied triples; excludes isolated atoms",
        )
    if extract:
        if any(not 0 <= i < n for i in extract) or len(extract) * x.shape[1] > 50000:
            raise ValueError("invalid frame index or extract exceeds 50000 atom positions")
        result["snapshots"] = [
            dict(
                frame=i,
                time_ps=float(t[i]),
                xyz_nm=x[i].tolist(),
                cell_nm=box[i].tolist(),
                box_nm=np.linalg.norm(box[i], axis=1).tolist(),
                whole_xyz_nm=continuous[i].tolist(),
                normal=normal[i].tolist(),
                atom_indices=list(range(x.shape[1])),
                nm_to_angstrom=10,
                concentration_block_sem_mol_L={
                    label: result[label]["block_sem_mol_L"] for label in ("C", "N")
                },
                edges_nm=edges.tolist(),
            )
            for i in extract
        ]
    return result


def analyze_segments(paths, topology, discard_ps, stride, replicas=None, seed=None, **options):
    import mdtraj as md

    if replicas:
        groups = [dict(paths=paths, seed=seed), *replicas]
        seeds = [g["seed"] for g in groups]
        if any(type(s) is not int or s <= 0 for s in seeds) or len(set(seeds)) != len(groups):
            raise ValueError("declare distinct positive seeds for independent replicas")
        files = [Path(p).resolve() for g in groups for p in g["paths"]]
        if len(set(files)) != len(files):
            raise ValueError("trajectory reused between replicas")
        runs = [
            analyze_segments(g["paths"], topology, discard_ps, stride, seed=g["seed"], **options)
            for g in groups
        ]
        ensemble = {}
        for label in ("C", "N"):
            means = np.array([r[label]["mol_L"] for r in runs])
            ensemble[label] = dict(
                mol_L=means.mean(axis=0).tolist(),
                replica_sem_mol_L=(means.std(axis=0, ddof=1) / np.sqrt(len(runs))).tolist(),
            )
        for run in runs:
            for frame in run.get("snapshots", []):
                frame["concentration_replica_sem_mol_L"] = {
                    key: value["replica_sem_mol_L"] for key, value in ensemble.items()
                }
        extra = {}
        if "hydrogen_dynamics" in runs[0]:
            from chem_compute_md.hbond_dynamics import combine

            extra["hydrogen_dynamics"] = combine(runs)
        return dict(
            **extra,
            replicas=runs,
            ensemble=ensemble,
            edges_nm=runs[0]["edges_nm"],
            weighting="equal per replica; independent seeds declared, independence not verified",
            scientific_qualification_passed=False,
        )
    if not paths or stride < 1:
        raise ValueError("require trajectories and positive stride")
    top = md.load_topology(str(topology))
    joined = None
    removed = total = 0
    sources = []
    for path in paths:
        if Path(path).suffix.lower() not in {".xtc", ".trr"}:
            raise ValueError("supply ordered XTC/TRR files")
        # Read native row vectors and integrator step. Trajectory reconstructs
        # a canonical cell from lengths and angles, losing arbitrary rotations.
        with md.open(str(path), "r") as f:
            count = len(f)
            if not count:
                raise ValueError("empty segment")
            total += count * top.n_atoms
            if total > 5000000:
                raise ValueError("analysis exceeds 5 million atom positions")
            xyz, times, steps, cells = f.read()[:4]
        if len(times) != count or xyz.shape[1] != top.n_atoms or cells is None:
            raise ValueError("incomplete frames, invalid periodic cell or atom count mismatch")
        if np.any(np.diff(times) <= 0):
            raise ValueError("time reset inside segment")
        overlap = 0
        if joined is not None:
            start = int(np.searchsorted(joined[1], times[0]))
            overlap = len(joined[1]) - start
            if any(
                not np.array_equal(joined[k][start:], v[:overlap])
                for k, v in ((0, xyz), (1, times), (3, cells))
            ):
                raise ValueError("conflicting overlap")
            if overlap == count:
                raise ValueError("segment contributes no new frames")
        removed += overlap
        sources.append((count - overlap, overlap, str(path)))
        part = [v[overlap:] for v in (xyz, times, steps, cells)]
        joined = (
            part
            if joined is None
            else [np.concatenate(pair) for pair in zip(joined, part, strict=True)]
        )
    xyz, times, steps, cells = joined
    start = int(np.searchsorted(times, discard_ps))
    result = analyze_frames(
        times_ps=times[start:], boxes_nm=cells[start:], xyz_nm=xyz[start:], stride=stride, **options
    )
    for snapshot in result.get("snapshots", []):
        index = start + snapshot["frame"] * stride
        local = index
        for length, overlap, path in sources:
            if local < length:
                snapshot.update(source_path=path, source_frame=local + overlap)
                break
            local -= length
        snapshot.update(
            joined_frame=index,
            step=int(steps[index]),
            topology=str(topology),
            atom_serials=[a.serial for a in top.atoms],
            atom_names=[a.name for a in top.atoms],
            seed=seed,
        )
    return dict(duplicates_removed=removed, seed=seed, **result)
