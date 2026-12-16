"""Contiguous per-replica C/N block statistics for downstream analysis."""

import hashlib
from pathlib import Path

import numpy as np

from chem_compute_md.time_statistics import elapsed_blocks


def exposure_blocks(t, z, edges, area, carbon, nitrogen, width, *, elapsed=False):
    if (len(t) // width) * (len(edges) - 1) > 100_000:
        raise ValueError("joint block output exceeds 100,000 block-layer values")
    counts = [
        np.array([np.histogram(frame, edges)[0] for frame in z[:, ids]])
        for ids in (carbon, nitrogen)
    ]
    carbon_counts, nitrogen_counts = counts
    conversion = area[:, None] * np.diff(edges) * 0.602214076
    c = carbon_counts / conversion
    n = nitrogen_counts / conversion
    occupied = (carbon_counts > 0) & (nitrogen_counts > 0)
    product = c * n
    rows = []
    for first in range(0, len(t), width):
        end = first + width
        sl = slice(first, end)
        rows.append(
            {
                "first_frame": first,
                "last_frame": end - 1,
                "frames": width,
                "first_time_ps": float(t[first]),
                "last_time_ps": float(t[end - 1]),
                "C_mean_mol_L": c[sl].mean(axis=0).tolist(),
                "N_mean_mol_L": n[sl].mean(axis=0).tolist(),
                "CN_mean_product_mol_L2": product[sl].mean(axis=0).tolist(),
                "joint_occupied_frames": occupied[sl].sum(axis=0).tolist(),
            }
        )
    result = {
        "schema_version": "chem.compute.md.joint-blocks.v1",
        "edges_nm": edges.tolist(),
        "weighting": "equal sampled frames; one record per contiguous per-replica block",
        "blocks": rows,
    }
    if elapsed:
        moments = elapsed_blocks(t, product, len(rows))
        fractions = elapsed_blocks(t, occupied, len(rows))
        result["elapsed"] = dict(
            weighting="left-held samples in equal-duration blocks over the observed time span",
            first_time_ps=float(t[0]),
            last_time_ps=float(t[-1]),
            block_duration_ps=float((t[-1] - t[0]) / len(rows)),
            CN_mean_product_mol_L2=moments.mean(axis=0).tolist(),
            CN_product_block_sem_mol_L2=(moments.std(axis=0, ddof=1) / np.sqrt(len(rows))).tolist(),
            joint_occupied_time_fraction=fractions.mean(axis=0).tolist(),
            joint_occupied_time_block_sem=(
                fractions.std(axis=0, ddof=1) / np.sqrt(len(rows))
            ).tolist(),
        )
    return result


def _stamp(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def observe_block_sources(topology, paths):
    return [(path, _stamp(path)) for name in (topology, *paths) for path in (Path(name),)]


def bind_block_sources(result, sources, steps, seed):
    identities = []
    for path, before in sources:
        if _stamp(path) != before:
            raise ValueError(f"joint block source changed during analysis: {path}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _stamp(path) != before:
            raise ValueError(f"joint block source changed during hashing: {path}")
        identities.append({"path": str(path.resolve()), "sha256": digest, "bytes": before[2]})
    evidence = result["joint_blocks"]
    evidence.update(seed=seed, topology=identities[0], segments=identities[1:])
    for row in evidence["blocks"]:
        row.update(
            first_step=int(steps[row["first_frame"]]), last_step=int(steps[row["last_frame"]])
        )
