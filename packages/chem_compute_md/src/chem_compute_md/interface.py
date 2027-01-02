"""Planar electrode observables for right-handed row-vector cells, nm and ps."""

from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from numpy.typing import NDArray

from .online import TrajectoryContinuityError

_FloatArray = NDArray[np.float64]


def _mic(d: _FloatArray, box: _FloatArray) -> _FloatArray:
    return d - box * np.rint(d / box)


@lru_cache(maxsize=16)
def _reduced_basis(components):
    from ase.geometry import minkowski_reduce

    # ASE's fast path tests half the shortest *basis* vector. In a skew
    # unreduced basis a combination such as b-a may be much shorter.
    reduced, _ = minkowski_reduce(np.reshape(components, (3, 3)))
    return reduced


def _vectors(d, cell):
    from ase.geometry import find_mic

    if cell.ndim == 3:
        if len(d) == len(cell) and not np.any(cell[:, ~np.eye(3, dtype=bool)]):
            lengths = cell.diagonal(axis1=1, axis2=2)
            return _mic(d, lengths.reshape((len(d),) + (1,) * (d.ndim - 2) + (3,)))
        if len(d) == len(cell) and np.array_equal(cell, np.broadcast_to(cell[0], cell.shape)):
            return _vectors(d, cell[0])
        return np.stack([_vectors(v, c) for v, c in zip(d, cell, strict=True)])
    if np.array_equal(cell, np.diag(cell.diagonal())):
        return _mic(d, cell.diagonal())
    reduced = _reduced_basis(tuple(cell.flat))
    rows = d.reshape(-1, 3)
    result = np.empty(rows.shape, dtype=float)
    # Bound the 27-neighbour temporary array when batching a long fixed cell.
    for start in range(0, len(rows), 8192):
        block = slice(start, start + 8192)
        result[block] = find_mic(rows[block], reduced)[0]
    return result.reshape(d.shape)


def _unwrap(x, cell):
    """Integrate nearest-image fractional increments in the arrival cell."""
    inverse = np.linalg.inv(cell)
    frac = x @ inverse
    steps = _vectors(np.diff(frac, axis=0) @ cell[1:], cell[1:])
    disp = np.concatenate([np.zeros_like(x[:1]), steps.cumsum(axis=0)])
    unfolded = np.concatenate([frac[:1], frac[:1] + (steps @ inverse[1:]).cumsum(axis=0)]) @ cell
    return disp, unfolded


class RDFRadiusError(ValueError):
    """A well-formed radial grid extends beyond the observed periodic cell limit."""

    def __init__(self, requested: float, limit: float):
        super().__init__(
            f"RDF radius {requested} nm exceeds half the minimum periodic cell height "
            f"({limit} nm) in the checked batch"
        )
        self.requested_nm = requested
        self.limit_nm = limit


def _bins(edges: Any, limit: float, *, bulk_rdf: bool = False) -> _FloatArray:
    e = np.asarray(edges, float)
    if (
        e.ndim != 1
        or len(e) < 2
        or not np.isfinite(e).all()
        or np.any(np.diff(e) <= 0)
    ):
        raise ValueError("require increasing finite edges within half the shortest periodic length")
    if np.abs(e).max() > limit:
        if bulk_rdf and e[0] == 0 and 0 < limit < np.inf:
            raise RDFRadiusError(float(e[-1]), float(limit))
        raise ValueError("require increasing finite edges within half the shortest periodic length")
    return e


def _projection(
    x: _FloatArray, box: _FloatArray, surface: list[int], edges_nm: Any
) -> tuple[_FloatArray, _FloatArray, _FloatArray, _FloatArray, _FloatArray, _FloatArray]:
    area_vector = np.cross(box[:, 0], box[:, 1])
    area = np.linalg.norm(area_vector, axis=1)
    normal = area_vector / area[:, None]
    # Project c directly. det(box) / area can turn a 2 nm period into
    # 1.9999999999999996 and wrap a point on the upper edge to the other side.
    period = np.einsum("fj,fj->f", box[:, 2], normal)[:, None]
    volume = period[:, 0] * area
    edges = _bins(edges_nm, period.min() / 2)
    projected = np.einsum("faj,fj->fa", x, normal)
    anchor = projected[:, surface[:1]]
    plane = _mic(projected[:, surface] - anchor, period)
    if np.any(np.ptp(plane, axis=1) >= period[:, 0] / 2):
        raise ValueError("select one compact surface layer")
    z = _mic(projected - anchor - plane.mean(axis=1, keepdims=True), period)
    return z, edges, area, normal, period, volume


def _intermediate_occupancy(
    x: _FloatArray,
    box: _FloatArray,
    surface: list[int],
    mobile: list[int],
    frames_kept: int,
    edges: _FloatArray,
    stride: int,
    raw_z: _FloatArray | None,
) -> NDArray[np.bool_]:
    """For each retained endpoint check all skipped frames since its predecessor."""
    incoming = np.ones((frames_kept, len(mobile)), dtype=bool)
    # Scan already decoded coordinates, not the trajectory. Only surface
    # and marker projections in this chunk are needed for intermediate frames.
    sites = surface + mobile
    chunk = min(4096, max(1, 250_000 // len(sites)))
    last = (frames_kept - 1) * stride
    for start in range(1, last, chunk):
        frames = np.arange(start, min(start + chunk, last))
        frames = frames[frames % stride != 0]
        if not len(frames):
            continue
        if raw_z is None:
            xyz = x[frames[:, None], sites]
            heights = _projection(xyz, box[frames], list(range(len(surface))), edges)[0][
                :, len(surface) :
            ]
        else:
            heights = raw_z[frames[:, None], mobile]
        present = (heights >= edges[0]) & (heights <= edges[-1])
        np.logical_and.at(incoming, frames // stride + 1, present)
    return incoming


def _profile(incoming, edges, area, block, times=None, elapsed_times=None, *, counts):
    density = counts / (area[:, None] * np.diff(edges))
    blocks = density.reshape(-1, block, len(edges) - 1).mean(axis=1) / 0.602214076
    alive = np.logical_and.accumulate(incoming, axis=0).sum(axis=1)
    extra = {}
    if elapsed_times is not None:
        from chem_compute_md.time_statistics import elapsed_blocks

        means = elapsed_blocks(elapsed_times, density / 0.602214076, len(blocks))
        extra.update(
            time_mean_mol_L=means.mean(axis=0).tolist(),
            time_block_sem_mol_L=(means.std(axis=0, ddof=1) / np.sqrt(len(means))).tolist(),
        )
    if times is not None:
        import hashlib

        from chem_compute_md.sampling_diagnostics import sampling_diagnostics

        series = np.column_stack((times, density / 0.602214076))
        diag = sampling_diagnostics(
            series.tolist(),
            sample_count=len(times),
            source_sha256=hashlib.sha256(series.astype("<f8").tobytes()).hexdigest(),
            metadata={"xaxis": "Time (ps)", "yaxis": "Concentration (mol/L)"},
            legends={i: f"bin_{i}" for i in range(len(edges) - 1)},
        )
        diag["profile_id"] = "md.interface.concentration.v1"
        diag["digest_scope"] = "derived time and molarity matrix, little-endian float64"
        extra["sampling"] = diag
    return dict(
        **extra,
        number_nm3=density.mean(axis=0).tolist(),
        mol_L=blocks.mean(axis=0).tolist(),
        block_sem_mol_L=(blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))).tolist(),
        block_means_mol_L=blocks.tolist(),
        half_drift_mol_L=(
            blocks[-(len(blocks) // 2) :].mean(axis=0) - blocks[: len(blocks) // 2].mean(axis=0)
        ).tolist(),
        continuous_survival=(alive / alive[0]).tolist() if alive[0] else None,
    )


def _molecule_graphs(
    specs: Iterable[JsonDict], atoms: int
) -> Iterator[tuple[list[int], NDArray[np.float64], Any]]:
    import networkx as nx

    used: set[int] = set()
    for spec in specs:
        graph = nx.Graph()
        if ("atom_index" in spec) == ("bonds" in spec):
            raise ValueError("provide bonds or one monatomic atom_index")
        if "atom_index" in spec:
            graph.add_node(spec["atom_index"])
        else:
            graph.add_edges_from(spec["bonds"])
        ids = sorted(graph)
        masses = np.asarray(spec["masses_da"], float)
        if (
            not ids
            or ids[0] < 0
            or ids[-1] >= atoms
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
        yield ids, masses, graph


def _molecules(specs, x, cell, unfolded, stride, origins=None):
    import networkx as nx

    whole = unfolded.copy()
    results = []
    for ids, masses, graph in _molecule_graphs(specs, x.shape[1]):
        for a, b in nx.bfs_edges(graph, ids[0]):
            whole[:, b] = whole[:, a] + _vectors(x[:, b] - x[:, a], cell)
        for a, b in graph.edges:
            if not np.allclose(
                whole[:, b] - whole[:, a], _vectors(x[:, b] - x[:, a], cell), atol=1e-6
            ):
                raise ValueError("inconsistent periodic bond cycle")
        com = np.average(whole[:, ids], axis=1, weights=masses)
        if origins is None:
            disp, lab = _unwrap(com[:, None], cell)
        else:
            from chem_compute_md.lammps_images import explicit_displacements

            disp, lab = explicit_displacements(com[:, None], cell, origins)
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
    species=None,
    rdf_edges_nm=None,
    layer_rdf_edges_nm=None,
    layer_geometry="lateral",
    alignment=None,
    hbonds=None,
    extract=None,
    max_lag_frames=None,
    stride=1,
    molecules=None,
    transport_fit_ps=None,
    sampling_diagnostics=False,
    joint_blocks=False,
    joint_contact_nm=None,
    shell=None,
    thermo=None,
    sampling_tick_ps=None,
    max_interval_ps=None,
    charge_profile=None,
    surface_motion=False,
    _step_lags_ps=None,
    _lammps_lab_nm=None,
    _lammps_origins_nm=None,
):
    from chem_compute_md.joint_blocks import sampled_geometry_digest

    single = np.asarray(times_ps).dtype == np.float32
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
    if surface_motion and stride != 1:
        raise ValueError("surface_motion requires stride=1")
    tick = sampling_tick_ps
    if tick is not None or max_interval_ps is not None:
        if (
            not tick
            or not max_interval_ps
            or not np.isfinite([tick, max_interval_ps]).all()
            or not 0 < tick <= max_interval_ps
            or stride != 1
            or max_lag_frames is not None
            or sampling_diagnostics
        ):
            raise ValueError(
                "irregular sampling needs positive tick and gap bound, stride=1, no frame lags or uniform diagnostics"
            )
        from chem_compute_md.time_statistics import tick_indices

        ticks = tick_indices(t, t[0], tick, max_interval_ps, single=single)
    else:
        from chem_compute_md.time_statistics import check_cadence

        check_cadence(t, {}, single=single)
    fixed = np.array_equal(box, np.broadcast_to(box[0], box.shape))
    if thermo:
        from chem_compute_md.solvent_shell import equilibrium

        balance = equilibrium(thermo, t, single=single)
    # Keep absolute metadata for frame pairing. Durations from verified
    # integer steps do not lose low-order bits at a large time origin.
    lags = t - t[0] if _step_lags_ps is None else _step_lags_ps
    if _lammps_lab_nm is not None:
        from chem_compute_md.lammps_images import explicit_displacements

        disp, unfolded = explicit_displacements(_lammps_lab_nm, box, _lammps_origins_nm)
    else:
        disp, unfolded = _unwrap(x, box)
    raw_x, raw_box = x, box
    if transport_fit_ps is not None:
        raw_t, raw_disp = lags, disp
    molecular, continuous = (
        _molecules(molecules, x, box, unfolded, stride, _lammps_origins_nm)
        if molecules else ([], unfolded[::stride])
    )
    disp, unfolded = disp[::stride], unfolded[::stride]
    hlag = (hbonds or {}).get("dynamics_max_lag_frames")
    if hlag is not None:
        if (
            type(hlag) is not int
            or not 1 <= hlag <= (ticks[-1] if tick else n - 1)
            or n * len(hbonds["triples"]) * (hlag + 1) > 100_000_000
        ):
            raise ValueError(
                "require a positive hydrogen bond lag below saved frame count and at most 100 million origin comparisons"
            )
        ht, hbox, hx = lags, box, x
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
    z, edges, area, normal, period, volume = _projection(x, box, surface, edges_nm)
    from chem_compute_md.double_layer import _bins as layer_bins
    from chem_compute_md.layer_pairs import layer_populations

    rz = None
    if transport_fit_ps is not None:
        rz, _, _, rn, _, _ = _projection(raw_x, raw_box, surface, edges_nm)
    intervals = {}
    if stride > 1:
        incoming = _intermediate_occupancy(raw_x, raw_box, surface, mobile, n, edges, stride, rz)
        intervals = {"C": incoming[:, : len(carbon)], "N": incoming[:, len(carbon) :]}
        del incoming
    profiles, populations = {}, []
    for label, sites in (("C", carbon), ("N", nitrogen)):
        heights = z[:, sites]
        counts = layer_populations(layer_bins(heights, edges), len(edges) - 1)
        occupied = (heights >= edges[0]) & (heights <= edges[-1])
        if stride > 1:
            intervals[label] &= occupied
        else:
            intervals[label] = occupied
        profiles[label] = _profile(
            intervals[label],
            edges,
            area,
            block_frames,
            t if sampling_diagnostics else None,
            elapsed_times=t if tick else None,
            counts=counts,
        )
        if joint_blocks:
            populations.append(counts)
        del heights, counts, occupied
        if max_lag_frames is None:
            del intervals[label]
    result = dict(
        frames=n,
        sampled_geometry_sha256=sampled_geometry_digest("", x, box),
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
        lag_ps=lags[::stride].tolist(),
        edges_nm=edges.tolist(),
        blocks=n // block_frames,
        survival_sampling=dict(
            retained_stride=stride,
            observed_frames=(n - 1) * stride + 1,
            maximum_observed_gap_ps=float(np.diff(lags[: (n - 1) * stride + 1]).max()),
            definition="C/N within outer edges. Continuous requires every recorded frame between retained endpoints. Intermittent tests endpoints only. Origins and reported lags use retained frames; unrecorded transitions are unresolved.",
        ),
        **profiles,
        scientific_qualification_passed=False,
        limitations=[
            "Atomic molarity along a cross b. Laboratory MSD includes cell motion; nonaffine MSD integrates minimum-image increments after mapping the preceding frame into the current cell. Assumes continuous lattice basis.",
            "Block SEM assumes independent blocks. continuous_survival and mobile_msd_nm2 use first origin",
            "Unwrapping assumes sub-half-box displacements. Check drift and sampling before diffusion fits",
        ],
    )
    if _lammps_lab_nm is not None:
        result["limitations"][0] = (
            "Explicit LAMMPS images. Laboratory MSD includes box motion; nonaffine MSD "
            "uses changes in unwrapped fractional coordinates relative to the cell origin, "
            "mapped into the arrival cell. Assumes continuous lattice basis."
        )
        result["limitations"][2] = (
            "Check for image resets at restarts and sampling gaps. Molecular centers use "
            "the first atom's explicit path and minimum-image bonds, not a second unwrap."
        )
    if tick:
        result["sampling_tick_ps"] = tick
        result["limitations"].append(
            "Frame summaries weight observations equally. Time-weighted estimates integrate left-held samples over the observed span and use equal-duration blocks. Lag pairs require observed endpoints. Continuity between samples is unknown."
        )
    if transport_fit_ps is not None:
        from chem_compute_md.region_transport import transport

        if len(raw_t) % (block_frames * stride):
            raise ValueError("transport requires complete pre-stride blocks")
        result["transport"] = transport(
            rz,
            edges,
            raw_t,
            raw_disp,
            rn,
            {"C": carbon, "N": nitrogen},
            transport_fit_ps,
            block_frames * stride,
            tick,
            step_lags=_step_lags_ps is not None,
        )
        increments = np.diff(raw_disp[:, mobile], axis=0)
        shortest_height = 1 / np.linalg.norm(np.linalg.inv(raw_box[1:]), axis=1).max(axis=1)
        ratios = np.linalg.norm(increments, axis=2) / (0.5 * shortest_height[:, None])
        risky = np.flatnonzero(np.any(ratios >= 0.9, axis=1))
        result["transport"]["image_sampling"] = dict(
            max_displacement_over_half_min_height=float(ratios.max()),
            flagged_intervals=len(risky),
            first_flagged_destination_frame=int(risky[0] + 1) if len(risky) else None,
            longest_saved_interval_ps=float(np.diff(raw_t).max()),
            interpretation="A ratio at least 0.9 flags an increment near the conservative half-height bound. Wrapped endpoints can hide additional image crossings at any ratio.",
        )
        if _lammps_lab_nm is not None:
            result["transport"]["image_sampling"].update(
                displacement="explicit",
                interpretation="Large displacements measured from LAMMPS images, not inferred by nearest-image steps. Check image resets and sampling cadence.",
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
            intermittent = []
            origins = []
            msd = []
            xy = disp[:, ids]
            for lag in range(max_lag_frames + 1):
                if lag:
                    alive = alive[:-1] & intervals[label][lag:]
                n_origins = int(inside[: n - lag].sum())
                origins.append(n_origins)
                survival.append(int(alive.sum()))
                intermittent.append(int((inside[: n - lag] & inside[lag:]).sum()))
                delta = xy[lag:] - xy[: n - lag]
                msd.append(
                    float((np.cross(delta, normal[: n - lag, None]) ** 2).sum(axis=2).mean())
                )
            result[label].update(
                continuous_pairs=survival,
                intermittent_pairs=intermittent,
                survival_all_origins=[
                    a / b if b else None for a, b in zip(survival, origins, strict=True)
                ],
                intermittent_all_origins=[
                    a / b if b else None for a, b in zip(intermittent, origins, strict=True)
                ],
                occupied_origins=origins,
            )
            result[label]["lateral_msd_nm2"] = msd
    if joint_blocks:
        from chem_compute_md.joint_blocks import exposure_blocks

        if stride != 1:
            raise ValueError("joint_blocks requires stride=1")
        result["joint_blocks"] = exposure_blocks(
            t, edges, area, populations, block_frames, elapsed=bool(tick)
        )
        del populations
    if surface_motion:
        from chem_compute_md.surface_motion import observe_motion, report_motion

        motion = {}
        anchor = surface[0]
        observe_motion(motion, x[:, anchor], z[:, anchor], normal, period[:, 0], t)
        result["surface_motion"] = report_motion(motion)
    contact = None
    if joint_contact_nm is not None:
        if not joint_blocks or not tick:
            raise ValueError("joint_contact_nm requires joint_blocks and the explicit time grid")
        from chem_compute_md.contact_exposure import attach_contact_blocks, contact_moments

        contact = contact_moments(
            x[:, carbon],
            x[:, nitrogen],
            box,
            layer_bins(z[:, mobile], edges),
            area,
            edges,
            joint_contact_nm,
            _vectors,
        )
        if charge_profile is None:
            attach_contact_blocks(
                result["joint_blocks"]["elapsed"], t, contact, joint_contact_nm, None
            )
    if charge_profile is not None:
        from chem_compute_md.charge_profile import analyze_charge

        result["charge_profile"] = analyze_charge(
            charge_profile,
            z,
            edges,
            area,
            block_frames,
            t if tick else None,
            joint=result.get("joint_blocks"),
            contact=(contact, joint_contact_nm) if contact is not None else None,
            frame_times=t,
            single=single,
        )
    # Reuse the same whole molecules as snapshots and COM. Endpoints may be farther
    # apart than half a cell even when every bond has an unambiguous nearest image.
    owners = {}
    if orientation or alignment:
        owners = {i: k for k, row in enumerate(molecular) for i in row["atom_indices"]}
    if orientation:
        a, b = zip(*(indices(pair) for pair in orientation), strict=True)
        v = _vectors(x[:, b] - x[:, a], box)
        if owners:
            bonded = np.array([i in owners and owners[i] == owners.get(j) for i, j in orientation])
            if np.any(bonded):
                v[:, bonded] = (
                    continuous[:, np.asarray(b)[bonded]] - continuous[:, np.asarray(a)[bonded]]
                )
            result["orientation_vectors"] = dict(
                bond_graph_pairs=int(bonded.sum()),
                minimum_image_pairs=int((~bonded).sum()),
            )
        norms = np.linalg.norm(v, axis=2)
        if np.any(norms == 0):
            raise ValueError("zero orientation vector")
        from .orientation_profile import accumulate, publish

        cos = np.einsum("faj,fj->fa", v, normal) / norms
        moments: JsonDict = {}
        accumulate(moments, edges, z[:, a], cos, t if tick else None)
        publish(moments, result, orientation)
        sums, counts = moments["sum"], moments["count"]
        result["orientation_cos_normal"] = [
            float(s / c) if c else None for s, c in zip(sums, counts, strict=True)
        ]
        block_cos = []
        for i in range(0, n, block_frames):
            sl = slice(i, i + block_frames)
            count = np.histogram(z[sl, a], edges)[0]
            weighted = np.histogram(z[sl, a], edges, weights=cos[sl])[0]
            block_cos.append(
                np.divide(weighted, count, out=np.full(len(count), np.nan), where=count > 0)
            )
        sem = np.std(block_cos, axis=0, ddof=1) / np.sqrt(len(block_cos))
        result["orientation_block_sem"] = [float(v) if np.isfinite(v) else None for v in sem]
        if tick:
            from chem_compute_md.time_statistics import elapsed_orientation

            bins = layer_bins(z[:, a], edges)
            estimates = [
                elapsed_orientation(t, bins == k, cos, n // block_frames)
                for k in range(len(edges) - 1)
            ]
            result["orientation_time_cos_normal"] = [value for value, _ in estimates]
            result["orientation_time_block_sem"] = [error for _, error in estimates]
        if np.allclose(normal, [0, 0, 1]):
            result["orientation_cos_z"] = result["orientation_cos_normal"]
    if layer_geometry not in ("lateral", "slab") or (
        layer_geometry == "slab" and layer_rdf_edges_nm is None
    ):
        raise ValueError("supply layer_rdf_edges_nm and lateral or slab geometry")
    if layer_rdf_edges_nm is not None:
        from chem_compute_md.layer_pairs import layers

        limit = (area / np.linalg.norm(box[:, :2], axis=2).max(axis=1)).min() / 2
        r = _bins(layer_rdf_edges_nm, limit)
        result["layer_CN"] = layers(
            x,
            box,
            z,
            edges,
            area,
            normal,
            carbon,
            nitrogen,
            r,
            block_frames,
            layer_geometry,
            times=t if tick else None,
        )
    if rdf_edges_nm is not None:
        r = _bins(rdf_edges_nm, 0.5 / np.linalg.norm(np.linalg.inv(box), axis=1).max(), bulk_rdf=True)
        if r[0] != 0:
            raise ValueError("RDF must start at zero")
        from chem_compute_md.online import pair_counts

        histograms = np.zeros((n // block_frames, len(r) - 1))
        for k in range(len(histograms)):
            sl = slice(k * block_frames, (k + 1) * block_frames)
            histograms[k] = pair_counts(x[sl], box[sl], carbon, nitrogen, r, _vectors)
        hist = histograms.sum(axis=0)
        denom = (
            4
            * np.pi
            / 3
            * np.diff(r**3)
            * len(carbon)
            * len(nitrogen)
            * (1 / volume).reshape(-1, block_frames).sum(axis=1)[:, None]
        )
        coordination = histograms.cumsum(axis=1) / (block_frames * len(carbon))
        ideal = 4 * np.pi / 3 * np.diff(r**3) * len(carbon) * len(nitrogen) * np.sum(1 / volume)
        result["CN"] = dict(
            edges_nm=r.tolist(),
            rdf=(hist / ideal).tolist(),
            rdf_block_sem=(
                (histograms / denom).std(axis=0, ddof=1) / np.sqrt(len(histograms))
            ).tolist(),
            coordination_block_sem=(
                coordination.std(axis=0, ddof=1) / np.sqrt(len(histograms))
            ).tolist(),
            coordination=(hist.cumsum() / (n * len(carbon))).tolist(),
            normalization="all pairs, full cell ideal gas, no slab/exclusion correction",
        )
    if alignment:
        from .alignment_stream import fit_batch

        ids = indices(alignment)
        one_graph = ids[0] in owners and all(owners.get(i) == owners[ids[0]] for i in ids)
        if one_graph:
            whole = continuous[:, ids]
        else:
            whole = _vectors(x[:, ids] - x[:, ids[:1]], box)
            result["limitations"].append(
                "Alignment spans undeclared or distinct molecules. Check that all fit atoms "
                "are nearest images of the first fit atom; long objects may fold."
            )
        _, fitted = fit_batch(whole)
        result["aligned"] = dict(
            indices=ids,
            image_policy="bond_graph" if one_graph else "first_atom_minimum_image",
            rmsd_nm=np.sqrt(((fitted - fitted[0]) ** 2).sum(axis=2).mean(axis=1)).tolist(),
            rmsf_nm=np.sqrt(fitted.var(axis=0).sum(axis=1)).tolist(),
        )
    contacts = {}
    if hbonds:
        from chem_compute_md.hbond_dynamics import bond_present, geometry, network_counts

        definition = geometry(hbonds)
        if hlag is None:
            hx, hbox = x, box
        else:
            from chem_compute_md.hbond_dynamics import dynamics

            result["hydrogen_dynamics"] = dict(
                lag_ps=(np.arange(hlag + 1) * tick if tick else ht[: hlag + 1] - ht[0]).tolist(),
                saved_frame_interval_ps=None if tick else float((ht[-1] - ht[0]) / (len(ht) - 1)),
                frames=len(ht),
                definition="All post-discard saved frames before stride. Conditional on an occupied origin with observed endpoint. Continuous requires all intervening frames and intermittent permits rebindings. Residence uses first occupied to first absent time for complete events. Bounds bracket single transitions within adjacent saved observations. Jackknife SEM assumes independent entry blocks. Censored and unresolved events can bias residence.",
            )
        result["hydrogen_bonds"] = []
        for donor, h, acceptor in map(indices, hbonds["triples"]):
            present = bond_present(hx, hbox, (donor, h, acceptor), hbonds, _vectors)
            edge = tuple(sorted((donor, acceptor)))
            details = {}
            if hlag is not None:
                details["dynamics"] = dynamics(present, ht, hlag, tick, block_frames * stride)
                present = present[::stride]
            contacts[edge] = contacts.get(edge, False) | present
            occupancy_blocks = present.reshape(-1, block_frames).mean(axis=1)
            details["occupancy_block_sem"] = float(
                occupancy_blocks.std(ddof=1) / np.sqrt(len(occupancy_blocks))
            )
            result["hydrogen_bonds"].append(
                dict(
                    donor=donor,
                    hydrogen=h,
                    acceptor=acceptor,
                    occupancy=float(present.mean()),
                    **details,
                )
            )
        counts = network_counts(contacts, n)
        result["hydrogen_network"] = dict(
            largest_component=counts[:, 1].tolist(),
            edges_per_frame=counts[:, 0].tolist(),
            geometry=definition,
            definition="Undirected donor-acceptor atom graph over supplied triples; excludes isolated atoms",
        )
        if tick:
            from chem_compute_md.time_statistics import elapsed_blocks

            counts = elapsed_blocks(t, counts, n // block_frames)
            means = counts.mean(axis=0)
            errors = counts.std(axis=0, ddof=1) / np.sqrt(len(counts))
            result["hydrogen_network"]["elapsed"] = dict(
                mean_edges=float(means[0]),
                mean_largest_component=float(means[1]),
                edges_block_sem=float(errors[0]),
                largest_component_block_sem=float(errors[1]),
                observed_duration_ps=float(t[-1] - t[0]),
            )
    if species:
        from chem_compute_md.double_layer import observables

        if stride != 1:
            raise ValueError("species residence requires stride=1")
        result.update(
            observables(
                species,
                x,
                box,
                t,
                z,
                edges,
                area,
                normal,
                carbon,
                nitrogen,
                block_frames,
                sampling_diagnostics,
                indices,
                _vectors,
                _profile,
                elapsed=bool(tick),
                contacts=contacts,
            )
        )
    if thermo:
        result["equilibration"] = balance
    if shell:
        from chem_compute_md.solvent_shell import shell_summary

        if stride != 1:
            raise ValueError("shell residence requires stride=1 to preserve continuous events")
        result["shell"] = shell_summary(
            shell,
            x,
            box,
            t,
            continuous,
            molecular,
            surface,
            carbon,
            nitrogen,
            _vectors,
            not thermo or balance["within_limits"],
            block_frames,
        )
        if extract is None and n * x.shape[1] <= 50000:
            extract = list(range(n))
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
    from chem_compute_md.trajectory_state import ANALYSIS_REFS
    from chem_compute_md.trajectory_stream import (
        _identity,
        blocks,
        xdr_discard_step,
        xdr_discard_time,
    )

    msd_only = options.get("detail") == "msd"
    rdf_only = options.get("detail") == "rdf"
    hbond_only = options.get("detail") == "hydrogen"
    align_only = options.get("detail") == "alignment"
    if align_only and ("native" in options or "aimd" in options):
        raise ValueError("streaming alignment requires XTC or TRR")
    standalone = msd_only or rdf_only or hbond_only or align_only
    water_request = (options.get("shell") or {}).get("nearest_water")
    cluster_request = (options.get("shell") or {}).get("water_cluster")
    exchange = rdf_only and options.get("rdf_sites", {}).get("neighbor_exchange")
    exit_cluster = bool(exchange and options.get("extract_turnover") and cluster_request is not None)
    if cluster_request is not None:
        if exit_cluster:
            if "oxygen_ids" not in cluster_request or "nearest_oxygen_count" in cluster_request:
                raise ValueError("RDF exit cluster requires fixed water oxygen_ids, not a nearest ranking")
            if ("molecules" in options) == ("molecule_blocks" in options):
                raise ValueError("RDF exit cluster requires one complete molecular partition")
        elif not msd_only or ("oxygen_ids" in cluster_request) == ("nearest_oxygen_count" in cluster_request):
            raise ValueError("water_cluster requires molecular MSD or fixed oxygen_ids with RDF last_exit_frames")
        if "radius_nm" not in options["shell"] and (
            "nearest_oxygen_count" not in cluster_request or water_request is not None
        ):
            raise ValueError("only nearest_oxygen_count alone can omit the shell radius")
    water_export = water_request is not None or cluster_request is not None
    if "topology_symbols" in options and not (msd_only or rdf_only):
        raise ValueError("topology_symbols requires XTC/TRR MSD or RDF")
    if water_request is not None and not msd_only:
        raise ValueError("nearest_water requires molecular MSD extracts")
    native_bulk = standalone and ("native" in options or "aimd" in options)

    requested_times = options.pop("extract_times_ps", None)
    if requested_times is not None and (
        not msd_only or native_bulk or replicas or not requested_times
        or not options.get("step_clock") or not options.get("step_interval")
        or not (options.get("molecules") or options.get("molecule_blocks"))
        or {"extract", "extract_turnover", "water_neighbor_scan", "slab_exchange"}.intersection(options)
        or (len(paths) > 1 and not (options.get("gromacs_binding") or options.get("openmm_binding")))
    ):
        raise TrajectoryContinuityError(
            "extract_times_ps replaces extract for one clocked molecular XTC/TRR MSD trajectory",
            "md_extract_time_input",
            "Use the original step_clock and step_interval. Select one source or bound segments; "
            "omit index, turnover and scan selectors.",
        )
    fixed = options.pop("fixed_molecule", None)
    if fixed is not None and (
        not msd_only or native_bulk or replicas
        or not (options.get("extract") or options.get("extract_turnover") or requested_times)
        or not (options.get("molecules") or options.get("molecule_blocks"))
    ):
        raise ValueError("fixed_molecule requires molecular MSD extracts from one XTC/TRR run")
    scan = options.pop("water_neighbor_scan", None)
    if scan is not None:
        if (not msd_only or native_bulk or replicas or not (options.get("molecules") or options.get("molecule_blocks"))
                or any(k in options for k in ("extract", "extract_turnover", "shell", "slab_exchange"))):
            raise ValueError("water_neighbor_scan replaces extract for one molecular XTC/TRR MSD trajectory")
        if len(paths) > 1 and not (options.get("gromacs_binding") or options.get("openmm_binding")):
            raise ValueError("water_neighbor_scan requires bound continuity or one segment at a time")
    slab = options.pop("slab_exchange", None)
    if slab is not None:
        if not msd_only or native_bulk or replicas or any(
            key in options for key in ("extract", "extract_turnover", "shell")
        ):
            raise ValueError("slab_exchange replaces extract for one XTC/TRR MSD trajectory")
        if len(paths) > 1 and not (options.get("gromacs_binding") or options.get("openmm_binding")):
            raise ValueError("slab_exchange requires bound continuity or one segment at a time")
    turnover = options.get("extract_turnover")
    if "extract_turnover" in options and (
        not turnover or not (msd_only or exchange) or native_bulk or replicas or "extract" in options
    ):
        raise ValueError("extract_turnover replaces extract for one XTC/TRR MSD or RDF exchange trajectory")
    if standalone:
        allowed = {
            "detail",
            "step_interval",
            "step_clock",
            "growing",
            "expected_last_step",
            "chunk_frames",
            "rebuild_changed",
            "extract",
            "isolate_failures",
            "replica_workers",
            "openmm_binding",
            "gromacs_binding",
            "resume_state",
            *ANALYSIS_REFS,
        }
        if not native_bulk and (msd_only or rdf_only):
            allowed.add("topology_symbols")
        if align_only:
            allowed.update({"alignment", "molecules", "molecule_blocks", "molecule_blocks_sha256"})
            if "molecule_blocks" in options and (
                "molecules" in options or "molecule_blocks_sha256" not in options
            ):
                raise ValueError("use bound OpenMM molecule_blocks instead of molecules")
            if not options.get("alignment"):
                raise ValueError("alignment detail requires fit atom indices")
        elif msd_only:
            if not native_bulk:
                allowed.update({"shell", "extract_turnover"})
                if water_request is not None:
                    allowed.add("hbonds")
            allowed.update(
                {
                    "msd_block_max_lag_frames",
                    "msd_directional",
                    "molecules",
                    "molecule_blocks",
                    "molecule_blocks_sha256",
                    "block_frames",
                }
            )
        elif hbond_only:
            allowed.update(
                {
                    "hbonds",
                    "sampling_tick_ps",
                    "max_interval_ps",
                    "residence_events",
                    "residence_event_page",
                    "residence_horizon_ps",
                }
            )
            if not options.get("hbonds") or (not native_bulk and not options.get("sampling_tick_ps")):
                raise ValueError("hydrogen detail requires hbonds and a saved time grid")
        else:
            allowed.update({"rdf_sites", "rdf_edges_nm", "extract_turnover"})
            if exit_cluster:
                allowed.update({"shell", "molecules", "molecule_blocks", "molecule_blocks_sha256"})
            if not native_bulk:
                allowed.update({"sampling_tick_ps", "max_interval_ps"})
            if not options.get("rdf_sites") or not options.get("rdf_edges_nm"):
                raise ValueError("rdf detail requires rdf_sites and rdf_edges_nm")
            if options["rdf_sites"].get("neighbor_exchange"):
                if native_bulk:
                    if stride != 1 or options.get("native", {}).get("engine") not in (
                        "lammps_real", "lammps_metal"
                    ):
                        raise ValueError("native neighbor_exchange requires LAMMPS atom IDs and stride=1")
                elif (
                    "sampling_tick_ps" not in options
                    and "max_interval_ps" not in options
                    and (options.get("gromacs_binding") or options.get("openmm_binding"))
                    and all(g.get("gromacs_binding") or g.get("openmm_binding") for g in replicas or [])
                    and options.get("step_clock")
                    and options.get("step_interval")
                ):
                    # Bound handoffs specify a fixed step interval. Use the same
                    # decimal clock as the frame reader, never the first XDR gap.
                    from .online import step_time

                    tick = step_time(
                        options["step_interval"], dict(options["step_clock"], origin_ps=0)
                    )
                    options.update(sampling_tick_ps=tick, max_interval_ps=tick)
                elif not options.get("sampling_tick_ps") or (
                    options.get("max_interval_ps") != options["sampling_tick_ps"]
                ):
                    raise ValueError("neighbor_exchange requires XTC/TRR with max_interval_ps equal to sampling_tick_ps")
        if native_bulk:
            if "native" in options and "aimd" in options:
                raise ValueError("select only one of native and aimd")
            allowed.update({"native", "aimd"})
            allowed.difference_update(
                {"growing", "chunk_frames", "rebuild_changed", "openmm_binding", "step_clock"}
            )
            if hbond_only or msd_only:
                allowed.difference_update({"extract","sampling_tick_ps","max_interval_ps"})
            if options.get("replica_workers", 1) != 1:
                raise ValueError("bounded native analysis reads one replica at a time")
        if extra_options := set(options) - allowed:
            raise ValueError(
                f"{options['detail']} detail does not use density or full options: {sorted(extra_options)}"
            )
    if msd_only:
        direction = options.setdefault("msd_directional", {})
        selections = [
            spec[key]
            for spec, key in (
                (direction, "mobile_atoms"),
                (options, "molecules"),
                (options, "molecule_blocks"),
            )
            if key in spec
        ]
        if len(selections) != 1 or not selections[0] or "msd_block_max_lag_frames" not in options:
            raise ValueError(
                "msd detail requires msd_block_max_lag_frames and one of mobile_atoms, "
                "molecules or molecule_blocks, not both atom and molecular selections"
            )
    if (msd_only or exit_cluster) and "molecule_blocks" in options:
        if "molecule_blocks_sha256" not in options and any(
            "virtual_sites_local" in b for b in options["molecule_blocks"]
        ):
            raise ValueError("virtual_sites_local requires a bound OpenMM molecule_blocks handoff")
        if msd_only:
            count = sum(b["count"] for b in options["molecule_blocks"])
            if count * options["block_frames"] > 16384:
                raise ValueError("block MSD accepts at most 16384 mass centers per block")
    if "native" in options and "aimd" in options:
        raise ValueError("choose either native or aimd trajectory input")
    if ("native" in options or "aimd" in options) and (
        options.pop("growing", False) or "chunk_frames" in options
    ):
        raise ValueError("growing and chunk_frames require an XTC/TRR source")
    charge = options.get("charge_profile", {})
    if "lammps_q" in charge and (
        charge["lammps_q"] is not True
        or set(charge) - {"lammps_q", "electrode_atoms"}
        or options.get("detail", "full") != "full"
        or options.get("native", {}).get("engine") not in ("lammps_real", "lammps_metal")
    ):
        raise ValueError("lammps_q requires native LAMMPS full analysis without another charge input")
    if "time_dependent" in options.get("charge_profile", {}) and (
        options.get("detail") == "density" or replicas or "aimd" in options
    ):
        raise ValueError(
            "Time-dependent charge requires separate full classical analysis for each replica"
        )
    if options.get("detail") == "density" and "max_lag_frames" in options:
        raise ValueError("max_lag_frames requires full analysis; use residence_lag_frames for streamed survival only")
    if options.get("detail") != "density" and "residence_lag_frames" in options:
        raise ValueError("residence_lag_frames requires density; full analysis uses max_lag_frames")
    if options.get("detail", "full") != "density" and options.pop("stream_joint_residence", False):
        raise ValueError("stream_joint_residence requires density detail")
    if options.get("detail", "full") != "density" and "charge_segment_page" in options:
        raise ValueError("charge_segment_page requires density detail")
    if options.get("detail", "full") != "density" and "observable_segment_page" in options:
        raise ValueError("observable_segment_page requires density detail")
    if options.get("detail", "full") != "density" and (
        "elapsed_window_ps" in options or "elapsed_windows_ps" in options
    ):
        raise ValueError("elapsed window queries require density detail")
    if options.get("detail", "full") != "density" and options.pop("elapsed_rdf", False):
        raise ValueError("elapsed_rdf requires density detail")
    if not msd_only and options.get("detail", "full") != "density" and (
        "msd_block_max_lag_frames" in options or "msd_directional" in options
    ):
        raise ValueError("block MSD requires density detail")
    if not hbond_only and options.get("detail", "full") != "density" and (
        "residence_events" in options
        or "residence_event_page" in options
        or "residence_horizon_ps" in options
    ):
        raise ValueError("residence event paging and common horizon queries require density or hydrogen detail")
    isolate = options.pop("isolate_failures", False)
    workers = options.pop("replica_workers", 1)
    if workers < 1 or workers > 4 or (workers > 1 and not standalone and options.get("detail") != "density"):
        raise ValueError("replica_workers must be 1-4; parallel reads require density, msd, rdf, alignment or hydrogen detail")
    if "step_clock" in options and ("native" in options or "aimd" in options):
        raise ValueError("step_clock is only supported for classical XTC/TRR")
    analyzed_sources: tuple[str | Path, ...] = ()
    embedded_dump = options.get("native", {}).get("order_from_dump")
    if embedded_dump and (topology is not None or not options["native"]["engine"].startswith("lammps")):
        raise ValueError("order_from_dump requires LAMMPS without a separate topology")
    if "aimd" in options or embedded_dump:
        # Embedded labels in the coordinate sources, not a separate topology.
        if not replicas:
            analyzed_sources = tuple(paths)
    else:
        analyzed_sources = (topology,)
        if not replicas and (native_bulk or not standalone) and options.get("detail") != "density":
            analyzed_sources = (topology, *paths)
    expected_sources = [_identity(path) for path in analyzed_sources]

    def verify_sources() -> None:
        if expected_sources != [_identity(path) for path in analyzed_sources]:
            raise ValueError("topology or trajectory source changed during analysis")

    template_digest = options.pop("molecule_blocks_sha256", None)
    if template_digest is not None:
        if not options.get("molecule_blocks") or not (align_only or msd_only or exit_cluster):
            raise ValueError("molecule_blocks_sha256 requires a molecular OpenMM handoff")
        if not options.get("openmm_binding") or any(
            not g.get("openmm_binding") for g in replicas or []
        ):
            raise ValueError("molecule_blocks_sha256 requires OpenMM binding for every seed")
    is_gromacs = "gromacs_binding" in options
    if is_gromacs and ("openmm_binding" in options or options.get("growing")):
        raise ValueError("GROMACS binding requires complete collected XTC/TRR files")
    binding_key = "gromacs_binding" if is_gromacs else "openmm_binding"
    binding = options.pop(binding_key, None)
    if binding is not None and ("native" in options or "aimd" in options):
        raise ValueError("interface binding requires production XTC/TRR files")
    if replicas:
        from chem_compute_md.joint_blocks import observe_segments, replica_hashes

        primary = dict(paths=paths, seed=seed, thermo=options.pop("thermo", None))
        if binding is not None:
            primary[binding_key] = binding
        groups = [primary, *replicas]
        if any("gromacs_binding" in g for g in groups) and not all(
            "gromacs_binding" in g and "openmm_binding" not in g for g in groups
        ):
            raise ValueError("keep the GROMACS binding for every collected seed")
        has_binding = any(g.get("openmm_binding") is not None for g in groups)
        selecting_pair = "representative_pair" in options.get("site_tracking", {})
        if any(g.get("thermo") for g in groups) and not all(g.get("thermo") for g in groups):
            raise ValueError("provide a separate thermodynamic trace for each seed")
        seeds = [g["seed"] for g in groups]
        if any(type(s) is not int or s <= 0 for s in seeds) or len(set(seeds)) != len(groups):
            raise ValueError("declare distinct positive seeds for independent replicas")
        files = [Path(p).resolve() for g in groups for p in g["paths"]]
        identities = {
            (s.st_dev, s.st_ino) for path in files if path.is_file() for s in (path.stat(),)
        }
        if len(set(files)) != len(files) or len(identities) != sum(
            path.is_file() for path in files
        ):
            raise ValueError("trajectory reused between replicas")
        states = options.pop("resume_state", {}) or {}
        if states and not any(str(s) in states for s in seeds):
            raise ValueError(
                "replica resume_state requires a map keyed by the requested seeds; "
                "use the correct replica receipts or start a new analysis"
            )
        if any("time_grid" in g for g in groups) and not options.get("sampling_tick_ps"):
            raise ValueError(
                "declare a time grid for the primary replica before overriding replica time grids"
            )

        def analyze_group(g):
            try:
                if has_binding and selecting_pair and g.get("openmm_binding") is None:
                    raise ValueError(
                        "representative_pair requires OpenMM binding for every bound replica"
                    )
                observed = observe_segments(g["paths"])
                overrides = {
                    key: g[key]
                    for key in ("expected_last_step", "extract", binding_key)
                    if key in g
                }
                if g.get("thermo"):
                    overrides["thermo"] = g["thermo"]
                if template_digest is not None:
                    overrides["molecule_blocks_sha256"] = template_digest
                run = analyze_segments(
                    g["paths"],
                    topology,
                    discard_ps,
                    stride,
                    seed=g["seed"],
                    resume_state=states.get(str(g["seed"])),
                    **(options | g.get("time_grid", {}) | overrides),
                )
                if run.get("pending_bytes") and run["pending_bytes"] == observed[-1][1][2]:
                    # A header on its own is not a trajectory sample.
                    observed.pop()
                return run, observed
            except (OSError, ValueError, EOFError, RuntimeError) as error:
                if not isolate:
                    raise
                failure = dict(seed=g["seed"], error=str(error))
                if isinstance(error, TrajectoryContinuityError):
                    failure.update(code=error.code, next_action=error.next_action)
                return failure, []

        active_workers = min(workers, len(groups))
        if active_workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=active_workers) as pool:
                analyzed = list(pool.map(analyze_group, groups))
        else:
            analyzed = [analyze_group(g) for g in groups]
        outcomes = [run for run, _ in analyzed]
        known = []
        for run in outcomes:
            if pin := run.get(binding_key):
                known.append(pin["segments_sha256"][: pin["verified_segments"]])
            elif rows := run.get("joint_blocks", {}).get("segments"):
                known.append([row["sha256"] for row in rows])
            else:
                known.append(None)
        hashes = replica_hashes([sources for _, sources in analyzed], known)
        # A copied trajectory can be split differently, or joined after a
        # restart. File hashes alone then miss the same sequence of samples.
        for run, identities_seen in zip(outcomes, hashes, strict=True):
            if fingerprint := run.get("sampled_geometry_sha256"):
                identities_seen.add("samples:" + fingerprint)
        # Each trajectory may be internally consistent but refer to a different
        # element or type at the same selected index. Never average such runs.
        orders = {}
        # A copy has a new inode. Reserve verified files before examining legacy
        # inputs, so isolation never drops the verified source in favour of a copy.
        used: set[str] = set()
        for i in sorted(range(len(groups)), key=lambda j: binding_key not in outcomes[j]):
            run = outcomes[i]
            next_orders = orders.copy()
            for label, identity in (
                ("AIMD element order", run.get("ordered_symbols_sha256")),
                ("LAMMPS dump order", run.get("lammps_dump_order")),
                ("MLMD model", run.get("mlmd", {}).get("model_sha256")),
                ("OpenMM ensemble", run.get("openmm_binding", {}).get("ensemble_sha256")),
                ("GROMACS collection", run.get("gromacs_binding", {}).get("ensemble_sha256")),
                (
                    "LAMMPS atom types",
                    run.get("lammps_type_evidence", {}).get("ordered_types_sha256"),
                ),
            ):
                if identity is None or next_orders.setdefault(label, identity) == identity:
                    continue
                error = f"inconsistent {label} across replicas at seed {run['seed']}"
                break
            else:
                if not used.intersection(hashes[i]):
                    orders = next_orders
                    used.update(hashes[i])
                    continue
                error = f"trajectory reused between replicas at seed {run['seed']}"
            if not isolate:
                raise ValueError(error)
            outcomes[i] = dict(seed=run["seed"], error=error)
        runs = [run for run in outcomes if "error" not in run]
        failures = [run for run in outcomes if "error" in run]
        if failures:
            partial_state = {
                str(run["seed"]): run.pop("resume_state") for run in runs if "resume_state" in run
            }
            carried = [run["seed"] for run in failures if states.get(str(run["seed"]))]
            partial_state.update({str(failed): states[str(failed)] for failed in carried})
            verify_sources()
            diagnostic = {}
            if fault := next((row for row in failures if "code" in row), None):
                diagnostic = dict(
                    reason=f"seed {fault['seed']}: {fault['error']}",
                    next_action=fault["next_action"], retry_permitted=False,
                )
            return dict(
                **diagnostic,
                **({"resume_state": partial_state} if partial_state else {}),
                **({"carried_prior_state_seeds": carried} if carried else {}),
                status="partial" if runs else "failed",
                replicas=runs,
                failed_replicas=failures,
                replica_workers=active_workers,
                blockers=["incomplete_replicas"],
                scientific_qualification_passed=False,
            )
        ensemble = {}
        for label in (() if standalone else ("C", "N")):
            means = np.array([r[label]["mol_L"] for r in runs])
            ensemble[label] = dict(
                mol_L=means.mean(axis=0).tolist(),
                replica_sem_mol_L=(means.std(axis=0, ddof=1) / np.sqrt(len(runs))).tolist(),
            )
            if "time_mean_mol_L" in runs[0][label]:
                time_means = [
                    r[label]["time_mean_mol_L"]
                    for r in runs
                    if r[label]["time_mean_mol_L"] is not None
                ]
                mean = np.mean(time_means, axis=0).tolist() if time_means else None
                sem = (
                    (np.std(time_means, axis=0, ddof=1) / np.sqrt(len(time_means))).tolist()
                    if len(time_means) > 1
                    else None
                )
                ensemble[label].update(
                    time_mean_mol_L=mean,
                    time_replica_sem_mol_L=sem,
                    time_contributing_replicas=len(time_means),
                )
        for run in runs:
            for frame in run.get("snapshots", []):
                frame["concentration_replica_sem_mol_L"] = {
                    key: value["replica_sem_mol_L"] for key, value in ensemble.items()
                }
        extra: JsonDict = {}
        if has_binding and any("openmm_binding" not in run for run in runs):
            extra["unverified_openmm_seeds"] = [
                run["seed"] for run in runs if "openmm_binding" not in run
            ]
        from chem_compute_md.layer_pairs import combine as combine_values

        if all("observed_time_range_ps" in run for run in runs):
            left = max(run["observed_time_range_ps"][0] for run in runs)
            right = min(run["observed_time_range_ps"][1] for run in runs)
            extra["common_observed_time_range_ps"] = [left, right] if left < right else None

        if rdf_only:
            curves = [run["rdf"] for run in runs]
            extra["rdf"] = dict(
                edges_nm=curves[0]["edges_nm"],
                **{
                    key: combine_values([r[key] for r in curves]) for key in ("g_r", "coordination")
                },
            )
            if all("g_r" in r.get("elapsed", {}) for r in curves):
                extra["rdf"]["elapsed"] = {
                    key: combine_values([r["elapsed"][key] for r in curves])
                    for key in ("g_r", "coordination")
                }

        if "species" in runs[0]:
            from chem_compute_md.double_layer import ensemble as combine_species

            extra.update(combine_species(runs))

        if "elapsed" in runs[0].get("joint_blocks", {}):
            elapsed_runs = [run["joint_blocks"]["elapsed"] for run in runs]
            extra["joint_elapsed"] = {
                key: combine_values([row[key] for row in elapsed_runs])
                for key in (
                    "CN_mean_product_mol_L2",
                    "joint_occupied_time_fraction",
                    "CN_covariance_mol_L2",
                    "C_minus_N_mean_mol_L",
                )
            }
            from chem_compute_md.hbond_dynamics import _summary

            extra["joint_elapsed"]["mean_complete_residence_ps"] = [
                _summary([layer["mean_complete_residence_ps"] for layer in layers])
                for layers in zip(*(row["joint_residence"] for row in elapsed_runs), strict=True)
            ]
        if "joint_elapsed" in runs[0]:
            empty = [None] * (len(runs[0]["edges_nm"]) - 1)
            extra["joint_elapsed"] = {}
            for field in (
                "CN_mean_product_mol_L2",
                "joint_occupied_time_fraction",
                "CN_covariance_mol_L2",
            ):
                extra["joint_elapsed"][field] = combine_values(
                    [run["joint_elapsed"][field] or empty for run in runs]
                )
        if "charge_profile" in runs[0]:
            profiles = [run["charge_profile"] for run in runs]
            extra["charge_profile"] = {
                key: combine_values([row[key] for row in profiles])
                for key in ("density_e_nm3", "cumulative_e_nm2")
            }
            elapsed_profiles = [
                row["elapsed"] for row in profiles if row.get("elapsed") is not None
            ]
            if len(elapsed_profiles) == len(profiles):
                extra["charge_profile"]["elapsed"] = {
                    key: combine_values([row[key] for row in elapsed_profiles])
                    for key in ("density_e_nm3", "cumulative_e_nm2")
                }

        for field in ("layer_CN", "CN"):
            if field in runs[0]:
                extra[field] = {
                    key: combine_values([run[field][key] for run in runs])
                    for key in ("rdf", "coordination", "time_rdf", "time_coordination")
                    if key in runs[0][field]
                }
        for field in ("orientation_cos_normal", "orientation_time_cos_normal"):
            if field in runs[0]:
                extra[field] = combine_values([run[field] for run in runs])
        if "shell" in runs[0]:
            from chem_compute_md.solvent_shell import combine_shells

            extra["shell"] = combine_shells(runs)
        if "precision" in runs[0]:
            extra["precision"] = {}
            for label in ("C", "N"):
                flags = [r["precision"][label]["within_limits"] for r in runs]
                extra["precision"][label] = {
                    "within_limits": (
                        np.all(flags, axis=0)
                        & (
                            np.array(ensemble[label]["replica_sem_mol_L"])
                            <= options["precision"]["max_sem_mol_L"]
                        )
                    ).tolist()
                }
        if "transport" in runs[0]:
            from chem_compute_md.region_transport import ensemble as combine_transport

            extra["transport"] = combine_transport(runs)
        networks = [
            row["hydrogen_network"]["elapsed"]
            for row in runs
            if "elapsed" in row.get("hydrogen_network", {})
        ]
        if networks:
            from chem_compute_md.hbond_dynamics import _summary

            extra["hydrogen_network_elapsed"] = {
                key: _summary([network[key] for network in networks])
                for key in ("mean_edges", "mean_largest_component")
            }
        if "resume_state" in runs[0]:
            extra["resume_state"] = {str(r["seed"]): r.pop("resume_state") for r in runs}
        if hbond_only or "hydrogen_dynamics" in runs[0]:
            from chem_compute_md.hbond_dynamics import combine

            extra["hydrogen_dynamics"] = combine(runs)
        if "residence_horizon_ps" in options:
            from chem_compute_md.stream_residence import summarize_replica_horizon

            extra["residence_at_horizon"] = summarize_replica_horizon(
                runs, options["residence_horizon_ps"]
            )
        verify_sources()
        return dict(
            **extra,
            replicas=runs,
            replica_workers=active_workers,
            **(dict(detail=options["detail"]) if standalone else dict(ensemble=ensemble, edges_nm=runs[0]["edges_nm"])),
            weighting=(
                "separate fits per replica, not pooled" if align_only
                else "equal per replica; independent seeds declared, independence not verified"
            ),
            scientific_qualification_passed=False,
        )
    if not paths or stride < 1:
        raise ValueError("require trajectories and positive stride")
    tracking = options.pop("site_tracking", None)
    if tracking is not None and (options.get("detail") == "density" or not options.get("extract")):
        raise ValueError("site_tracking requires full analysis with explicit extract frames")

    def finish_full(run: JsonDict) -> JsonDict:
        if tracking is not None:
            from chem_compute_md.site_tracking import track_sites

            track_sites(run, tracking, options["surface"], options.get("molecules", []))
            if "representative_pair" in tracking:
                from chem_compute_md.site_tracking import representative_pair

                run["representative_pair"] = representative_pair(run, tracking, options["surface"])
        verify_sources()
        return run

    if native_bulk:
        bounded_analysis: Callable[..., JsonDict]
        if hbond_only:
            from chem_compute_md.bulk_hydrogen import bounded_hydrogen

            bounded_analysis = bounded_hydrogen
        elif msd_only:
            from chem_compute_md.bulk_msd import bounded_msd

            bounded_analysis = bounded_msd
        else:
            from chem_compute_md.bulk_rdf import bounded_frames

            bounded_analysis = bounded_frames

        for key in ANALYSIS_REFS:
            options.pop(key, None)
    if "native" in options:
        from chem_compute_md.trajectory_sources import native_frames

        if options.pop("detail", "full") not in ("full", "rdf", "hydrogen", "msd") or options.pop(
            "resume_state", None
        ):
            raise ValueError("native files require full, rdf, msd or hydrogen detail without resume_state")
        result = native_frames(
            paths,
            topology,
            options.pop("native"),
            discard_ps,
            stride,
            seed,
            options,
            bounded_analysis if native_bulk else analyze_frames,
            paired=tracking is not None and "representative_pair" in tracking,
            full=not native_bulk or msd_only,
        )
        return finish_full(result)
    if "aimd" in options:
        from chem_compute_md.trajectory_sources import aimd_frames

        if options.pop("detail", "full") not in ("full", "rdf", "hydrogen", "msd") or options.pop(
            "resume_state", None
        ):
            raise ValueError("AIMD trajectories require full, rdf, msd or hydrogen detail without resume_state")
        result = aimd_frames(
            paths[0],
            options.pop("aimd"),
            discard_ps,
            stride,
            seed,
            options,
            bounded_analysis if native_bulk else analyze_frames,
            continuations=paths[1:],
        )
        return finish_full(result)
    import mdtraj as md

    from chem_compute_md.joint_blocks import bind_block_sources, observe_block_sources

    indexed_sources = fixed is not None or water_export or turnover or slab is not None or scan is not None
    if binding is not None or exchange or indexed_sources:
        bound_sources = observe_block_sources(topology, paths)
    if binding is not None:
        bound_clock = options.get("step_clock")
        interval = options.get("step_interval")
        final_step = options.get("expected_last_step")
        prefix_allowed = options.get("growing", False) and final_step is None

    def verify_binding(run: JsonDict, *, whole_branch=False) -> dict[int, str]:
        from chem_compute_md.joint_blocks import hash_block_sources

        if binding is None:
            frames = run["rdf"].get("turnover_frames") if exchange else None
            if indexed_sources:
                frames = run["indexed_snapshots"]
            if not frames and not whole_branch:
                return {}
            # Last exit depends on the suffix, including files *after* the event.
            indices = range(len(bound_sources)) if whole_branch else sorted(
                {0, *(1 + f["source_segment"] for f in frames)}
            )
            rows = hash_block_sources([bound_sources[i] for i in indices])
            return {i: str(row["sha256"]) for i, row in zip(indices, rows, strict=True)}
        if not isinstance(bound_clock, dict) or type(interval) is not int:
            raise ValueError("interface binding requires the complete sampling clock")
        from chem_compute_md.trajectory_sources import interface_trajectory_digest

        evidence = run.get("joint_blocks", {})
        if detail == "full" and "topology" in evidence and "segments" in evidence:
            rows = [evidence["topology"], *evidence["segments"]]
        else:
            rows = hash_block_sources(bound_sources)
        # Validate the entire manifest, then compare only the observed files.
        # A changed or partially written last TRR never counts as a prefix.
        segments = binding["segments_sha256"]
        observed = interface_trajectory_digest(
            seed,
            bound_clock,
            interval,
            binding["last_step"],
            str(rows[0]["sha256"]),
            segments,
            binding["ensemble_sha256"],
            binding.get("atomic_numbers_sha256"),
            engine="gromacs" if is_gromacs else "openmm",
        )
        count = len(rows) - 1
        if (
            observed != binding["trajectory_sha256"]
            or [r["sha256"] for r in rows[1:]] != segments[:count]
            or (
                not prefix_allowed
                and (count != len(segments) or final_step != binding["last_step"])
            )
        ):
            engine = "GROMACS" if is_gromacs else "OpenMM"
            mismatch = next(
                (i for i, row in enumerate(rows[1:]) if i >= len(segments) or row["sha256"] != segments[i]),
                None,
            )
            reason = (
                f"segment index {mismatch} (zero-based) does not match the ordered segment hashes"
                if mismatch is not None else "check seed, topology, clock and segments"
            )
            raise TrajectoryContinuityError(
                f"{engine} interface binding mismatch: {reason}",
                "md_trajectory_binding_mismatch",
                "Restore the original ordered segments and binding per seed. Keep independent runs "
                "separate; use replicas with isolate_failures=true to read valid runs.",
            )
        if template_digest is not None:
            from .openmm_msd import template_binding

            expected = template_binding(
                options["molecule_blocks"], binding["ensemble_sha256"], str(rows[0]["sha256"])
            )
            if expected != template_digest:
                raise ValueError("OpenMM molecule template, ensemble or GRO mismatch")
            run["molecule_blocks_sha256"] = expected
        run[binding_key] = dict(
            binding, status="verified" if count == len(segments) else "verified_prefix",
            verified_segments=count, seed=seed,
        )
        return {i: str(row["sha256"]) for i, row in enumerate(rows)}

    top = md.load_topology(str(topology))

    detail = options.pop("detail", "full")
    state = options.pop("resume_state", None)
    if detail in ("density", "msd", "rdf", "hydrogen", "alignment"):
        # A seed map is a valid receipt, not a corrupt single state. A
        # silent cold replay would discard its per-replica source bindings.
        if state and all(str(k).isdecimal() and isinstance(v, dict) for k, v in state.items()):
            raise ValueError("single trajectory requires the resume_state for its own seed")
        options.update(_vectors=_vectors, _bins=_bins, _unwrap=_unwrap)
        crop = options.pop("shell", None) if msd_only or exit_cluster else None
        shell_bonds = options.pop("hbonds", None) if msd_only else None
        if shell_bonds is not None:
            count = len(turnover or requested_times or options.get("extract") or [])
            if (water_request or {}).get("scan_changes"):
                if count < 2 or count * len(shell_bonds["triples"]) > 4096:
                    raise ValueError("shell hbonds scan requires at least two extracts and at most 4096 frame-triples")
            elif count != 2:
                raise ValueError("MSD shell hbonds requires two extracted frames")
            if "dynamics_max_lag_frames" in shell_bonds:
                raise ValueError("use detail=hydrogen for dynamics, not two shell observations")
        if crop and (
            (options.get("extract") is None and not turnover and not requested_times)
            or not (options.get("molecules") or options.get("molecule_blocks"))
        ):
            raise ValueError("MSD or RDF exit shell requires extract and complete molecular groups")
        bonded_pairs = None
        if detail == "density" and options.get("orientation") and options.get("molecules"):
            from .orientation_profile import BondedPairs

            bonded_pairs = BondedPairs(
                options["orientation"], options.pop("molecules"), top.n_atoms
            )
            if "shell" in options:
                options["_shell_groups"] = bonded_pairs.groups
        elif "shell" in options:
            options["_shell_groups"] = [
                ids for ids, _, _ in _molecule_graphs(options.pop("molecules", []), top.n_atoms)
            ]
        from chem_compute_md.trajectory_stream import density

        centers = None
        if (msd_only or exit_cluster) and ("molecules" in options or "molecule_blocks" in options):
            from chem_compute_md.msd_sites import MolecularCenters, expand_blocks

            mobile_groups = options.get("molecules") or expand_blocks(
                options["molecule_blocks"], top.n_atoms
            )
            centers = MolecularCenters(_molecule_graphs(mobile_groups, top.n_atoms))
        fit = None
        if align_only:
            from .alignment_stream import StreamFit
            from .msd_sites import expand_blocks

            fit_groups = options.get("molecules", [])
            if template_digest is not None:
                fit_groups = expand_blocks(
                    options["molecule_blocks"], top.n_atoms, anchor=options["alignment"][0]
                )
            fit = StreamFit(
                options["alignment"], top.n_atoms, _molecule_graphs(fit_groups, top.n_atoms)
            )
            if template_digest is not None and fit.graph is None:
                raise ValueError("fit atoms must belong to one resolved TOP molecule")
        symbols = None
        if rdf_only or msd_only:
            from .trajectory_sites import xdr_elements

            symbols, element_source = xdr_elements(
                top, options.pop("topology_symbols", None), water_request,
                (binding or {}).get("atomic_numbers_sha256"),
            )
            if water_request is not None and element_source == "caller_declared":
                water_request = dict(water_request, symbols=symbols)
        if rdf_only or "msd_directional" in options:
            from chem_compute_md.trajectory_sites import resolve_groups

            resolve_groups(options, top, symbols)
        # The molecular partition is for imaging just the two checked endpoints.
        # Do not change the pinned atom RDF or compute an unrelated COM time series.
        stream_options = options
        if exit_cluster:
            stream_options = {k: v for k, v in options.items() if k not in ("molecules", "molecule_blocks")}
        result = density(
            paths,
            topology,
            top.n_atoms,
            discard_ps,
            stride,
            seed,
            state,
            stream_options,
            _projection,
            openmm_ensemble=binding["ensemble_sha256"] if binding is not None and not is_gromacs else None,
            msd_only=msd_only,
            centers=None if exit_cluster else centers,
            requested_times=requested_times,
            scan_selected=slab is not None or scan is not None,
            rdf_only=rdf_only,
            hbond_only=hbond_only,
            fit=fit,
            bonded_pairs=bonded_pairs,
        )

        if rdf_only:
            from chem_compute_md.trajectory_sites import site_summary

            radial = result["rdf"]
            radial["site_summary"] = {
                key: site_summary(radial[key], top, symbols) for key in ("reference", "neighbors")
            }
        if msd_only:
            from chem_compute_md.msd_sites import summarize_sites

            summarize_sites(result["block_msd"], top, symbols)
            if result["block_msd"]["directional"]["drift_reference_atom_indices"]:
                result["limitations"] = (
                    "Raw lab_msd_nm2 and nonaffine_msd_nm2 do not subtract drift. "
                    "Directional fits use relative motion, not absolute self-diffusion. "
                    + result["limitations"]
                )
        if rdf_only or msd_only:
            result["rdf" if rdf_only else "block_msd"]["element_source"] = element_source
            if element_source in ("parsed_unverified", "unresolved_openmm_elements"):
                result["limitations"] += (
                    " Topology element labels are unverified; use topology_symbols for ambiguous atom names."
                )
        radial = result["rdf"] if exchange else {}
        last_exit = radial.get("last_exit_frames", [])
        source_hashes = verify_binding(result, whole_branch=bool(last_exit))
        if last_exit:
            import hashlib
            import json

            population = radial["coordination_population"]
            context = [
                [source_hashes[i + 1] for i in range(len(paths))],
                radial["reference"], radial["neighbors"],
                float(population["cutoff_nm"]), population["inclusive"],
                # Checkpoints may encode an integral time (including zero) as int.
                [float(t) for t in result["observed_time_range_ps"]], result["frames"],
            ]
            pin = hashlib.sha256(json.dumps(context, separators=(",", ":")).encode()).hexdigest()
            for ref in last_exit:
                ref["exit_context_sha256"] = pin
        for ref in radial.get("turnover_frames", []) + last_exit:
            ref.update(topology_sha256=source_hashes[0], segment_sha256=source_hashes[1 + ref["source_segment"]])
        if turnover:
            if (exchange or any("exit_context_sha256" in ref for ref in turnover)) and turnover != last_exit:
                raise TrajectoryContinuityError(
                    "Last exit does not match the selected RDF interval or trajectory branch",
                    "md_last_exit_mismatch",
                    "Restore all original ordered segments, selection and window. Copy both "
                    "rdf.last_exit_frames from the matching branch for RDF extraction.",
                )
            for i, (ref, frame) in enumerate(zip(turnover, result["indexed_snapshots"], strict=True)):
                keys = ("seed", "source_segment", "source_frame", "joined_frame", "time_ps")
                mismatch = [k for k in keys if ref[k] != frame[k]]
                if ref["topology_sha256"] != source_hashes[0]:
                    mismatch.append("topology_sha256")
                if ref["segment_sha256"] != source_hashes[1 + frame["source_segment"]]:
                    mismatch.append("segment_sha256")
                if mismatch:
                    raise TrajectoryContinuityError(
                        f"Turnover source or time mismatch at extract_turnover[{i}]: {', '.join(mismatch)}",
                        "md_turnover_source_mismatch",
                        "Restore the original ordered segments, topology, seed and clock, or rerun "
                        "event detection on the current inputs and copy their turnover_frames to "
                        "extract_turnover. Matching times alone do not identify the source.",
                    )
        if crop or scan is not None:
            virtual = sum(
                b["count"] * len(b.get("virtual_sites_local", []))
                for b in options.get("molecule_blocks", [])
            )
            if centers is None or len(centers.indices) + virtual != top.n_atoms:
                raise ValueError("MSD or RDF exit shell requires a complete molecular partition")
        if scan is not None:
            from .solvent_shell import scan_water_neighbors

            result["water_neighbor_scan"] = scan_water_neighbors(
                result.pop("indexed_snapshots"), scan, centers, symbols, element_source,
                source_hashes, _vectors,
            )
        if slab is not None:
            from .slab_exchange import observe_slab

            result["slab_exchange"] = observe_slab(
                result.pop("indexed_snapshots"), slab, centers, source_hashes, stride, _vectors
            )
        if centers is not None:
            centers.annotate_snapshots(
                result, symbols if element_source == "verified_openmm" else None, _vectors
            )
            if fixed is not None:
                from .solvent_shell import fixed_molecule

                result["fixed_molecule"] = fixed_molecule(
                    result["indexed_snapshots"], fixed, source_hashes, result.get(binding_key),
                    symbols, element_source,
                )
            if crop:
                from .solvent_shell import snapshot_shell

                for frame in result["indexed_snapshots"]:
                    frame["shell"] = snapshot_shell(frame, crop, _vectors)
                if cluster_request is not None:
                    from .solvent_shell import water_candidates

                    if element_source == "caller_declared":
                        cluster_request = dict(cluster_request, symbols=symbols)
                    water_candidates(
                        result["indexed_snapshots"], cluster_request, source_hashes, top.n_atoms
                    )
                    if exit_cluster:
                        pair = [f["shell"]["water_cluster"] for f in result["indexed_snapshots"]]
                        ids = [item.get("particle_ids") for item in pair]
                        status = "same_particles" if ids[0] == ids[1] else "particle_mismatch"
                        if None in ids:
                            status = "incomplete_selection"
                        radial["last_exit_cluster"] = dict(
                            status=status, frame_status=[item["status"] for item in pair],
                            both_handoffs=status == "same_particles" and all("handoff" in item for item in pair),
                            center=crop["center"], oxygen_ids=cluster_request["oxygen_ids"],
                            extraction_radius_nm=crop["radius_nm"],
                        )
                if water_request is not None:
                    from .solvent_shell import water_candidates, water_shell_change

                    snapshots = result["indexed_snapshots"]
                    pair = water_candidates(snapshots, water_request, source_hashes, top.n_atoms)
                    if water_request.get("scan_changes"):
                        from .solvent_shell import shell_hydrogen_geometry, water_shell_events

                        events = result["water_shell_events"] = water_shell_events(
                            snapshots, pair, source_hashes, result.get(binding_key), _vectors
                        )
                        if shell_bonds is not None and events["status"] == "observed":
                            events["hydrogen_geometry"] = shell_hydrogen_geometry(
                                snapshots, shell_bonds, symbols, _vectors, source_hashes
                            )
                    if len(snapshots) == 2:
                        result["water_shell_change"] = water_shell_change(
                            snapshots, pair, source_hashes, result.get(binding_key), _vectors
                        )
                        change = result["water_shell_change"]
                        if shell_bonds is not None and change["status"] == "observed":
                            from .solvent_shell import annotate_shell_bonds

                            annotate_shell_bonds(change, snapshots, shell_bonds, symbols, _vectors)
        verify_sources()
        return result
    if options.pop("growing", False):
        raise ValueError("growing requires density detail")
    if state:
        raise ValueError("resume_state requires density detail")
    sources = None
    if options.get("joint_blocks"):
        sources = bound_sources if binding is not None else observe_block_sources(topology, paths)
    history = []
    step_clock = options.pop("step_clock", None)
    reader = blocks(
        paths,
        top.n_atoms,
        options.pop("chunk_frames", 256),
        options.pop("step_interval", None),
        options.pop("expected_last_step", None),
        history,
        max_interval_ps=options.get("max_interval_ps"),
        step_clock=step_clock,
        cadence={"tick_ps": options.get("sampling_tick_ps")},
    )
    parts = []
    start = total = 0
    threshold = xdr_discard_time(discard_ps)
    first_step = xdr_discard_step(discard_ps, step_clock)
    for batch in reader:
        skip = int(
            np.searchsorted(batch[1], threshold) if first_step is None
            else np.searchsorted(batch[2], first_step)
        )
        start += skip
        if skip == len(batch[1]):
            continue
        total += (len(batch[1]) - skip) * top.n_atoms
        if total > 5000000:
            raise ValueError("use density summary for more than 5 million retained atom positions")
        parts.append(tuple(v[skip:] for v in batch))
    if not parts:
        raise ValueError("no frames after discard")
    xyz, times, steps, cells = [np.concatenate(v) for v in zip(*parts, strict=True)]
    parts.clear()
    removed = sum(row[1] for row in history)
    precision = options.pop("precision", None)
    from chem_compute_md.online import analysis_times

    result = analyze_frames(
        times_ps=analysis_times(steps, step_clock) if step_clock else times.astype(np.float32),
        _step_lags_ps=analysis_times(steps - steps[0], step_clock, relative=True)
        if step_clock
        else None,
        boxes_nm=cells,
        xyz_nm=xyz,
        stride=stride,
        **options,
    )
    if step_clock is not None:
        result["validated_step_clock"] = step_clock
    if precision:
        result["precision"] = {}
        for label in ("C", "N"):
            row = result[label]
            ok = (
                (result["blocks"] >= precision["min_blocks"])
                & (np.array(row["block_sem_mol_L"]) <= precision["max_sem_mol_L"])
                & (np.abs(row["half_drift_mol_L"]) <= precision["max_half_drift_mol_L"])
                & (np.array(row["mol_L"]) > 0)
            )
            result["precision"][label] = {"within_limits": ok.tolist(), "limits": precision}
    crop = result.get("shell", {}).get("representative")
    if sources is not None:
        bind_block_sources(result, sources, steps, seed)
    for snapshot in [*result.get("snapshots", []), *([crop] if crop else [])]:
        index = start + snapshot["frame"] * stride
        local = index
        for path, overlap, length, _, _ in history:
            if local < length:
                snapshot.update(source_path=path, source_frame=local + overlap)
                break
            local -= length
        snapshot.update(
            joined_frame=index,
            step=int(steps[index - start]),
            topology=str(topology),
            atom_serials=[top.atom(i).serial for i in snapshot["atom_indices"]],
            atom_names=[top.atom(i).name for i in snapshot["atom_indices"]],
            seed=seed,
        )
    verify_binding(result)
    return finish_full(dict(duplicates_removed=removed, seed=seed, **result))
