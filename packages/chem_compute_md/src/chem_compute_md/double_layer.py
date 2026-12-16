"""Molecular site profiles and simultaneous exposure in planar layers."""

import hashlib

import numpy as np

from chem_compute_md.layer_pairs import combine
from chem_compute_md.sampling_diagnostics import sampling_diagnostics


def _bins(z, edges):
    ids = np.searchsorted(edges, z, side="right") - 1
    ids[z == edges[-1]] = len(edges) - 2
    return ids


def _residence_error(start, duration, nblocks, width):
    """Delete one entry-time block at a time without splitting dwell events."""
    ids = start // width
    counts = np.bincount(ids, minlength=nblocks)
    sums = np.bincount(ids, weights=duration, minlength=nblocks)
    support = int(np.count_nonzero(counts))
    result = dict(entry_blocks=support, residence_jackknife_sem_ps=None)
    if not support:
        return dict(**result, residence_status="no_complete_events")
    if support < 2 or nblocks < 4:
        return dict(**result, residence_status="insufficient_entry_blocks")
    estimates = (duration.sum() - sums) / (len(duration) - counts)
    result.update(
        residence_status="conditional_on_independent_entry_blocks",
        residence_jackknife_sem_ps=float(np.sqrt(nblocks - 1) * estimates.std()),
    )
    return result


def observables(
    specs, x, box, t, z, edges, area, normal, c, n, block, diagnostics, indices, vectors, profile
):
    rows = []
    used = set()
    for spec in specs:
        name = spec["name"]
        sites = indices(spec["sites"])
        if not name or name in used:
            raise ValueError("require unique species names")
        used.add(name)
        bins = _bins(z[:, sites], edges)
        row = dict(
            name=name,
            sites=sites,
            profile=profile(z[:, sites], edges, area, block, t if diagnostics else None),
            layers=[],
        )
        if "tips" in spec:
            tips = spec["tips"]
            if len(tips) != len(sites) or any(len(pair) != 2 for pair in tips):
                raise ValueError("one pair of water hydrogen indices per site required")
            indices(sites + [i for pair in tips for i in pair])
            a, b = zip(*tips, strict=True)
            d = vectors(x[:, a] - x[:, sites], box) + vectors(x[:, b] - x[:, sites], box)
            norms = np.linalg.norm(d, axis=2)
            if np.any(norms < 1e-10):
                raise ValueError("undefined water midpoint direction")
            cos = np.einsum("faj,fj->fa", d, normal) / norms
            row["cos_normal"] = []
        for k in range(len(edges) - 1):
            mask = bins == k
            trans = np.diff(mask.astype(np.int8), axis=0, prepend=0, append=0)
            _, start = np.where(trans.T == 1)
            _, stop = np.where(trans.T == -1)
            ok = (start > 0) & (stop < len(t))
            duration = t[stop[ok]] - t[start[ok]]
            row["layers"].append(
                dict(
                    complete_events=len(duration),
                    **_residence_error(start[ok], duration, len(t) // block, block),
                    left_censored=int(mask[0].sum()),
                    right_censored=int(mask[-1].sum()),
                    mean_complete_residence_ps=float(duration.mean()) if len(duration) else None,
                )
            )
            if "tips" in spec:
                row["cos_normal"].append(float(cos[mask].mean()) if mask.any() else None)
        rows.append(row)
    both = []
    cb, nb = _bins(z[:, c], edges), _bins(z[:, n], edges)
    for k in range(len(edges) - 1):
        event = (cb == k).any(1) & (nb == k).any(1)
        means = event.reshape(-1, block).mean(1)
        item = dict(
            probability=float(event.mean()),
            time_fraction=float(np.average(event[:-1], weights=np.diff(t))),
            transitions=int(np.count_nonzero(np.diff(event))),
            sampling_status="constant" if event.all() or not event.any() else "observed_changes",
            block_sem=float(means.std(ddof=1) / np.sqrt(len(means))),
        )
        if diagnostics:
            trace = np.column_stack((t, event)).astype("<f8")
            item["sampling"] = sampling_diagnostics(
                trace.tolist(),
                sample_count=len(t),
                source_sha256=hashlib.sha256(trace.tobytes()).hexdigest(),
                metadata={"xaxis": "Time (ps)", "yaxis": "C and N present"},
                legends={0: "joint"},
            )
        both.append(item)
    return dict(species=rows, joint_exposure=both)


def ensemble(runs):
    rows = []
    for group in zip(*(r["species"] for r in runs), strict=True):
        item = dict(name=group[0]["name"], mol_L=combine([s["profile"]["mol_L"] for s in group]))
        if "cos_normal" in group[0]:
            item["cos_normal"] = combine([s["cos_normal"] for s in group])
        item["residence_ps"] = combine(
            [[v["mean_complete_residence_ps"] for v in s["layers"]] for s in group]
        )
        rows.append(item)
    return dict(
        species=rows,
        joint_exposure=combine([[v["probability"] for v in r["joint_exposure"]] for r in runs]),
        joint_time_fraction=combine(
            [[v["time_fraction"] for v in r["joint_exposure"]] for r in runs]
        ),
    )
