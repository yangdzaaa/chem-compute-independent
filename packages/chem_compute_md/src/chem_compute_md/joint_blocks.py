"""Contiguous per-replica C/N block statistics for downstream analysis."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from chem_compute_md.time_statistics import (
    elapsed_blocks,
    residence_bounds,
    residence_error,
    residence_survival,
)


def _joint_residence(times, occupied, width, boundaries):
    changes = np.diff(occupied.astype(np.int8), axis=0, prepend=0, append=0)
    rows = []
    entry_blocks = np.searchsorted(boundaries[1:-1], times, side="right")
    count = len(boundaries) - 1
    evidence = np.zeros((count, 3, occupied.shape[1]))
    for layer, transitions in enumerate(changes.T):
        entries = np.flatnonzero(transitions == 1)
        exits = np.flatnonzero(transitions == -1)
        survival = residence_survival(times, entries, exits)
        complete = (entries > 0) & (exits < len(times))
        completed_blocks = entry_blocks[entries[complete]]
        censored_blocks = entry_blocks[entries[(entries > 0) & (exits == len(times))]]
        entries, exits = entries[complete], exits[complete]
        durations = times[exits] - times[entries]
        evidence[:, 0, layer] = np.bincount(completed_blocks, minlength=count)
        evidence[:, 1, layer] = np.bincount(censored_blocks, minlength=count)
        evidence[:, 2, layer] = np.bincount(completed_blocks, weights=durations, minlength=count)
        rows.append(
            dict(
                complete_events=len(entries),
                left_censored=bool(occupied[0, layer]),
                right_censored=bool(occupied[-1, layer]),
                mean_complete_residence_ps=float(durations.mean()) if len(entries) else None,
                mean_complete_residence_bounds_ps=residence_bounds(times, entries, exits),
                residence_survival=survival,
                **residence_error(times, entries, durations, width, elapsed=True),
            )
        )
    return rows, evidence


def exposure_blocks(t, edges, area, counts, width, *, elapsed=False):
    if (len(t) // width) * (len(edges) - 1) > 100_000:
        raise ValueError("joint block output exceeds 100,000 block-layer values")
    carbon_counts, nitrogen_counts = counts
    volumes = area[:, None] * np.diff(edges)
    conversion = volumes * 0.602214076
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
                "C_atom_observations": carbon_counts[sl].sum(axis=0).tolist(),
                "N_atom_observations": nitrogen_counts[sl].sum(axis=0).tolist(),
                "mean_volume_nm3": volumes[sl].mean(axis=0).tolist(),
            }
        )
    result = {
        "schema_version": "chem.compute.md.joint-blocks.v1",
        "edges_nm": edges.tolist(),
        "weighting": "equal sampled frames; one record per contiguous per-replica block",
        "blocks": rows,
    }
    if elapsed:
        size = len(rows)
        c_blocks, n_blocks, moments, fractions = (
            elapsed_blocks(t, values, size) for values in (c, n, product, occupied)
        )
        mean_c, mean_n, mean_product = (v.mean(axis=0) for v in (c_blocks, n_blocks, moments))
        omit_c, omit_n, omit_product = (
            (v.sum(axis=0) - v) / (size - 1) for v in (c_blocks, n_blocks, moments)
        )
        omit_covariance = omit_product - omit_c * omit_n
        difference = c_blocks - n_blocks
        time_count_c, time_count_n, time_volume = (
            elapsed_blocks(t, values, size) for values in (carbon_counts, nitrogen_counts, volumes)
        )
        boundaries = np.linspace(t[0], t[-1], size + 1)
        residence, residence_blocks = _joint_residence(t, occupied, width, boundaries)
        result["elapsed"] = dict(
            weighting="left-held samples in equal-duration blocks over the observed time span",
            first_time_ps=float(t[0]),
            last_time_ps=float(t[-1]),
            block_duration_ps=float((t[-1] - t[0]) / len(rows)),
            CN_mean_product_mol_L2=mean_product.tolist(),
            CN_product_block_sem_mol_L2=(moments.std(axis=0, ddof=1) / np.sqrt(len(rows))).tolist(),
            joint_occupied_time_fraction=fractions.mean(axis=0).tolist(),
            joint_occupied_time_block_sem=(fractions.std(axis=0, ddof=1) / np.sqrt(size)).tolist(),
            C_minus_N_mean_mol_L=difference.mean(axis=0).tolist(),
            C_minus_N_block_sem_mol_L=(difference.std(axis=0, ddof=1) / np.sqrt(size)).tolist(),
            CN_covariance_mol_L2=(mean_product - mean_c * mean_n).tolist(),
            CN_covariance_block_jackknife_sem_mol_L2=(
                np.sqrt(size - 1) * omit_covariance.std(axis=0)
            ).tolist(),
            blocks=[
                dict(
                    start_ps=float(boundaries[i]),
                    end_ps=float(boundaries[i + 1]),
                    C_mean_count=time_count_c[i].tolist(),
                    N_mean_count=time_count_n[i].tolist(),
                    mean_volume_nm3=time_volume[i].tolist(),
                    joint_occupied_time_fraction=fractions[i].tolist(),
                    CN_covariance_mol_L2=(moments[i] - c_blocks[i] * n_blocks[i]).tolist(),
                    joint_residence_completed_entries=residence_blocks[i, 0].astype(int).tolist(),
                    joint_residence_censored_entries=residence_blocks[i, 1].astype(int).tolist(),
                    joint_residence_completed_duration_ps=residence_blocks[i, 2].tolist(),
                )
                for i in range(size)
            ],
            joint_residence=residence,
            joint_residence_definition="Consecutive observed co-occupancy in a layer by any selected C and N. Blocks attribute an event to its observed entry time and follow it to its exit or trajectory end. Bounds assume single transitions between saved frames. Boundary-censored events are excluded from means.",
        )
    return result


_Stamp = tuple[int, int, int, int, int]


def _stamp(path: Path) -> _Stamp:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def observe_block_sources(
    topology: str | Path, paths: Sequence[str | Path]
) -> list[tuple[Path, _Stamp]]:
    return observe_segments((topology, *paths))


def observe_segments(paths: Sequence[str | Path]) -> list[tuple[Path, _Stamp]]:
    return [(path, _stamp(path)) for path in map(Path, paths)]


def sampled_geometry_digest(
    previous: str, xyz: NDArray[np.float32 | np.float64], cells: NDArray[np.float32 | np.float64]
) -> str:
    """Fingerprint ordered, sampled geometries (nm), independent of file/chunk boundaries.

    Chain one complete frame at a time so a density checkpoint can continue
    without reading coordinates from earlier segments. Preserve exact decoded
    values, except for the sign of zero as in XDR overlap checks.
    """
    prefix = bytes.fromhex(previous)
    batch = max(1, 65536 // (xyz.shape[1] + 3))
    for start in range(0, len(xyz), batch):
        section = slice(start, start + batch)
        rows = np.concatenate((xyz[section], cells[section]), axis=1, dtype="<f8")
        rows[rows == 0] = 0.0
        for frame in np.ascontiguousarray(rows):
            digest = hashlib.sha256(prefix)
            digest.update(frame)
            prefix = digest.digest()
    return prefix.hex()


def periodic_prefix(state: dict, selected: int, width: int, xyz: NDArray, cells: NDArray) -> None:
    """A second, exact first-block witness for orthorhombic XDR image changes."""
    previous = state.pop("pending_wrapped_sha256", None) if selected else ""
    if previous is None:  # Legacy partial block, or a non-axis-aligned cell earlier in this block.
        return
    count = min(width - selected, len(xyz))
    cells = cells[:count]
    lengths = np.diagonal(cells, axis1=1, axis2=2)
    if np.any(lengths <= 0) or np.count_nonzero(cells) != lengths.size:
        return
    # Match wrapping at the decoded coordinate precision, with no tolerance
    # or binning. Never substitute these images into the displacements.
    digest = sampled_geometry_digest(previous, xyz[:count] % lengths[:, None].astype(xyz.dtype), cells)
    key = "first_block_wrapped_sha256" if selected + count == width else "pending_wrapped_sha256"
    state[key] = digest


def replica_hashes(
    sources: list[list[tuple[Path, _Stamp]]], known: list[list[str] | None]
) -> list[set[str]]:
    """Compare copies across seeds without rehashing every archived trajectory.

    The boundary samples are a rejection filter only. An actual match requires
    the full file digest. Reuse any hashes already verified during analysis.
    """
    if all(row is not None for row in known):
        return [set(row or []) for row in known]
    sizes: dict[int, list[tuple[int, int]]] = {}
    for i, group in enumerate(sources):
        for j, (_, before) in enumerate(group):
            sizes.setdefault(before[2], []).append((i, j))
    hashes: list[set[str]] = [set() for _ in sources]
    for size, members in sizes.items():
        if not size or len({i for i, _ in members}) < 2:
            continue
        candidates: dict[bytes, list[tuple[int, int]]] = {}
        for i, j in members:
            path, before = sources[i][j]
            with path.open("rb") as stream:
                sample = stream.read(4096)
                if size > 4096:
                    stream.seek(max(4096, size - 4096))
                    sample += stream.read(4096)
            if _stamp(path) != before:
                raise ValueError(f"replica source changed during analysis: {path}")
            candidates.setdefault(hashlib.sha256(sample).digest(), []).append((i, j))
        for fingerprint, matches in candidates.items():
            if len({i for i, _ in matches}) < 2:
                continue
            for i, j in matches:
                verified = known[i]
                if size <= 8192:
                    hashes[i].add(fingerprint.hex())
                elif verified is None:
                    hashes[i].add(str(hash_block_sources([sources[i][j]])[0]["sha256"]))
                else:
                    hashes[i].add(verified[j])
    return hashes


def hash_block_sources(sources: list[tuple[Path, _Stamp]]) -> list[dict[str, str | int]]:
    identities: list[dict[str, str | int]] = []
    digests = {}
    for path, before in sources:
        if _stamp(path) != before:
            raise ValueError(f"joint block source changed during analysis: {path}")
        # An AIMD file is both the embedded topology and the trajectory.
        if (path, before) not in digests:
            with path.open("rb") as stream:
                digests[path, before] = hashlib.file_digest(stream, "sha256").hexdigest()
        digest = digests[path, before]
        if _stamp(path) != before:
            raise ValueError(f"joint block source changed during hashing: {path}")
        identities.append({"path": str(path.resolve()), "sha256": digest, "bytes": before[2]})
    return identities


def bind_block_sources(result, sources, steps, seed):
    identities = hash_block_sources(sources)
    evidence = result["joint_blocks"]
    evidence.update(seed=seed, topology=identities[0], segments=identities[1:])
    for row in evidence["blocks"]:
        row.update(
            first_step=int(steps[row["first_frame"]]), last_step=int(steps[row["last_frame"]])
        )
