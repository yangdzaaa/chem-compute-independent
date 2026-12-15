"""Lateral pair distributions conditioned on membership in the same surface layer."""

import numpy as np


def nullable(a):
    return np.where(np.isfinite(a), a, None).tolist()


def combine(values):
    a = np.asarray(values, float)
    return dict(
        mean=nullable(a.mean(axis=0)), replica_sem=nullable(a.std(axis=0, ddof=1) / np.sqrt(len(a)))
    )


def layers(x, box, z, edges, area, normal, carbon, nitrogen, r, block):
    from ase.geometry import find_mic

    shape = (len(x) // block, len(edges) - 1, len(r) - 1)
    if r[0] != 0 or np.prod(shape) > 2_000_000 or len(x) * len(carbon) * len(nitrogen) > 50_000_000:
        raise ValueError("layer RDF requires zero start, <=2M block bins and <=50M frame pairs")
    hist = np.zeros(shape)
    ideal = np.zeros((*shape[:2], 1))
    exposure = np.zeros_like(ideal)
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
            ideal[k, j] += len(c) * len(n) / area[i]
            if len(c) and len(n):
                for start in range(0, len(c) * len(n), 16384):
                    idx = np.arange(start, min(start + 16384, len(c) * len(n)))
                    d = c[idx // len(n)] - n[idx % len(n)]
                    radius = find_mic(d, plane, pbc=[True, True, False])[1]
                    hist[k, j] += np.histogram(radius, r)[0]
    result = dict(
        edges_nm=r.tolist(),
        pairs=hist.sum(0).astype(int).tolist(),
        normalization="All same-layer C-N pairs, including intramolecular. Annulus area times sum(C*N/area). Cumulative coordination per observed C. Missing support in any block leaves SEM undefined.",
    )
    for key, num, den in (
        ("rdf", hist, ideal * np.pi * np.diff(r**2)),
        ("coordination", hist.cumsum(-1), exposure),
    ):
        with np.errstate(invalid="ignore"):
            result[key] = nullable(num.sum(0) / den.sum(0))
            result[key + "_block_sem"] = nullable((num / den).std(0, ddof=1) / np.sqrt(shape[0]))
    return result
