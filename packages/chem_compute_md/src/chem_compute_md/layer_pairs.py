"""Lateral pair distributions conditioned on membership in the same surface layer."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def layer_populations(bins, layers):
    """Count sites by frame and layer without retaining an atom-by-layer grid."""
    counts = np.empty((len(bins), layers), dtype=np.int64)
    # Bound temporary indices in full analyses while preserving streaming chunks.
    chunk = max(1, 262_144 // max(layers, bins.shape[1]))
    for start in range(0, len(bins), chunk):
        part = bins[start : start + chunk]
        frames, sites = np.nonzero((part >= 0) & (part < layers))
        index = frames * layers + part[frames, sites]
        counts[start : start + chunk] = np.bincount(
            index, minlength=len(part) * layers
        ).reshape(-1, layers)
    return counts


def nullable(a: NDArray[np.float64] | np.float64) -> Any:
    return np.where(np.isfinite(a), a, np.asarray(None)).tolist()


def combine(values: Sequence[Any]) -> dict[str, Any]:
    a = np.asarray(values, float)
    return dict(
        mean=nullable(a.mean(axis=0)), replica_sem=nullable(a.std(axis=0, ddof=1) / np.sqrt(len(a)))
    )


def _volume(r, heights, lo, hi):
    # Cross section at signed distance u has area pi*(r²-u²).
    total = np.zeros_like(r)
    for height in heights:
        a = np.minimum(r, height - lo)
        b = np.minimum(r, hi - height)
        total += np.pi * (r * r * (a + b) - (a**3 + b**3) / 3)
    return np.diff(total)


def layers(x, box, z, edges, area, normal, carbon, nitrogen, r, block, geometry, times=None):
    from ase.geometry import find_mic

    shape = (len(x) // block, len(edges) - 1, len(r) - 1)
    if r[0] != 0 or np.prod(shape) > 2_000_000 or len(x) * len(carbon) * len(nitrogen) > 50_000_000:
        raise ValueError("layer RDF requires zero start, <=2M block bins and <=50M frame pairs")
    hist = np.zeros(shape)
    ideal = np.zeros(shape)
    exposure = np.zeros((*shape[:2], 1))
    if times is not None:
        elapsed = np.diff(times, append=times[-1])
        time_hist = np.zeros(shape[1:])
        time_ideal = np.zeros_like(time_hist)
        time_exposure = np.zeros((shape[1], 1))
    slab = geometry == "slab"
    for i, cell in enumerate(box):
        k = i // block
        direction = normal[i]
        # Restore both atoms to the same slab image before lateral projection.
        height = x[i] @ direction
        jumps = np.rint((height - height[0] - z[i] + z[i, 0]) / (cell[2] @ direction))
        pos = x[i] - jumps[:, None] * cell[2]
        pos -= (pos @ direction)[:, None] * direction
        plane = np.array([*cell[:2], direction])
        bins = np.searchsorted(edges, z[i], side="right") - 1
        bins[z[i] == edges[-1]] = len(edges) - 2
        for j in range(len(edges) - 1):
            c = pos[carbon][bins[carbon] == j]
            n = pos[nitrogen][bins[nitrogen] == j]
            exposure[k, j] += len(c)
            if times is not None:
                time_exposure[j] += elapsed[i] * len(c)
            if len(c) and len(n):
                if slab:
                    cz = z[i, carbon][bins[carbon] == j]
                    nz = z[i, nitrogen][bins[nitrogen] == j]
                    lo, hi = edges[j : j + 2]
                    reference = _volume(r, cz, lo, hi) * len(n) / (area[i] * (hi - lo))
                else:
                    reference = len(c) * len(n) * np.pi * np.diff(r**2) / area[i]
                ideal[k, j] += reference
                if times is not None:
                    time_ideal[j] += elapsed[i] * reference
                for start in range(0, len(c) * len(n), 16384):
                    idx = np.arange(start, min(start + 16384, len(c) * len(n)))
                    d = c[idx // len(n)] - n[idx % len(n)]
                    radius = find_mic(d, plane, pbc=[True, True, False])[1]
                    if slab:
                        radius = np.hypot(radius, cz[idx // len(n)] - nz[idx % len(n)])
                    counts = np.histogram(radius, r)[0]
                    hist[k, j] += counts
                    if times is not None:
                        time_hist[j] += elapsed[i] * counts
    result = dict(
        edges_nm=r.tolist(),
        geometry=geometry,
        pairs=hist.sum(0).astype(int).tolist(),
        reference_pairs=ideal.sum(0).tolist(),
        center_frames=exposure.sum(0)[:, 0].astype(int).tolist(),
        normalization="All same-layer C-N pairs, including intramolecular. Annulus area times sum(C*N/area). Cumulative coordination per observed C. Missing support in any block leaves SEM undefined.",
    )
    if slab:
        result["normalization"] = (
            "Same-layer 3D distances with in-plane PBC only. Shell volume clipped at both layer faces per C times instantaneous uniform N density in that layer. Includes intramolecular pairs."
        )
    for key, num, den in (
        ("rdf", hist, ideal),
        ("coordination", hist.cumsum(-1), exposure),
    ):
        with np.errstate(invalid="ignore"):
            result[key] = nullable(num.sum(0) / den.sum(0))
            result[key + "_block_sem"] = nullable((num / den).std(0, ddof=1) / np.sqrt(shape[0]))
    if times is not None:
        with np.errstate(invalid="ignore"):
            result["time_rdf"] = nullable(time_hist / time_ideal)
            result["time_coordination"] = nullable(time_hist.cumsum(-1) / time_exposure)
        result["time_center_exposure_ps"] = time_exposure[:, 0].tolist()
        result["time_pairs_ps"] = time_hist.tolist()
        result["time_reference_pairs_ps"] = time_ideal.tolist()
        result["time_weighting"] = (
            "left-held pair counts, reference volumes, and carbon exposure over the observed span"
        )
    return result
