"""Use the XDR block estimator for clocked, bounded native trajectories."""

from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict

from .joint_blocks import sampled_geometry_digest
from .msd_images import sample_path
from .msd_sites import MolecularCenters, expand_blocks, record_sites, select_sites
from .online import observe_msd, report_msd


def bounded_msd(
    *,
    times_ps: Any,
    xyz_nm: Any,
    boxes_nm: Any,
    stride: int,
    _step_lags_ps: Any,
    block_frames: int,
    msd_block_max_lag_frames: int,
    msd_directional: JsonDict,
    _lammps_lab_nm: Any = None,
    _lammps_origins_nm: Any = None,
    **options: Any,
) -> JsonDict:
    from .interface import _molecule_graphs, _unwrap, _vectors

    times = np.asarray(times_ps, dtype=float)
    width, lag = block_frames, msd_block_max_lag_frames
    if stride < 1 or width < 2 or len(times[::stride]) < width:
        raise ValueError("native MSD requires a positive stride and at least one complete block")
    cell = np.asarray(boxes_nm, dtype=float)
    x = np.asarray(xyz_nm, dtype=float)
    atoms = x.shape[1]
    centers = None
    if "molecules" in options or "molecule_blocks" in options:
        groups = options.get("molecules") or expand_blocks(options["molecule_blocks"], atoms)
        centers = MolecularCenters(_molecule_graphs(groups, atoms))
    tracers, indices = select_sites(msd_directional, centers, [], atoms, width, lag, None)
    coords = x if _lammps_lab_nm is None else _lammps_lab_nm
    lags = _step_lags_ps[::stride][1 : lag + 1]
    state: JsonDict = {}
    # Accumulate all raw steps, even across chunks with no selected origin.
    chunk = min(4096, max(1, 100_000 // len(indices)))
    for i in range(0, len(times), chunk):
        raw = slice(i, i + chunk)
        box = cell[raw]
        sites = coords[raw][:, indices]
        if centers is not None:
            sites = centers.sample(sites, box, _vectors)
        sampled = sample_path(
            state,
            sites,
            box,
            i,
            stride,
            _vectors,
            origins=None if _lammps_origins_nm is None else _lammps_origins_nm[raw],
        )
        if len(sampled):
            keep = slice((-i) % stride, None, stride)
            observe_msd(
                state,
                sampled,
                box[keep],
                times[raw][keep],
                width,
                lag,
                _unwrap,
                direction=msd_directional,
                verified_lags=lags,
            )
    block = report_msd(state, width, lag, direction=msd_directional, verified_lags=lags)
    record_sites(block, options, stride, msd_directional, tracers, centers)
    if _lammps_lab_nm is not None:
        block["image_sampling"]["scope"] = (
            "All retained raw intervals. Measured LAMMPS images, not nearest-image steps. "
            "Check for image resets on restart; large shifts are not necessarily aliased."
        )
    selected = times[::stride]
    return dict(
        detail="msd",
        frames=len(selected),
        blocks=state["blocks"],
        pending_frames=len(state["pending_time"]),
        time_range_ps=[float(selected[0]), float(selected[-1])],
        sampled_geometry_sha256=sampled_geometry_digest("", x[::stride], cell[::stride]),
        block_msd=block,
        scientific_qualification_passed=False,
        limitations="Bounded full read (5 million atom positions before discard); no streaming resume or independence qualification.",
    )
