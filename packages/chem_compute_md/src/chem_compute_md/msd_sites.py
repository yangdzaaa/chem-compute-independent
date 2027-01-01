"""Make bonded molecules whole before sampling their centers of mass."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class MolecularCenters:
    """Compile validated disjoint graphs into batched, parent-first bond updates."""

    def __init__(self, groups: Iterable[tuple[list[int], Array, Any]]) -> None:
        import networkx as nx  # type: ignore[import-untyped]

        self.indices: list[int] = []
        offsets: list[int] = []
        weights: list[float] = []
        levels: dict[int, list[tuple[int, int]]] = defaultdict(list)
        closures: list[tuple[int, int]] = []
        for ids, masses, graph in groups:
            offset = len(self.indices)
            offsets.append(offset)
            self.indices.extend(ids)
            weights.extend((masses / masses.sum()).tolist())
            position = {atom: offset + i for i, atom in enumerate(ids)}
            depth = {ids[0]: 0}
            tree = set()
            for a, b in nx.bfs_edges(graph, ids[0]):
                depth[b] = depth[a] + 1
                levels[depth[a]].append((position[a], position[b]))
                tree.add(tuple(sorted((a, b))))
            for a, b in graph.edges:
                if tuple(sorted((a, b))) not in tree:
                    closures.append((position[a], position[b]))
        self.levels = [np.asarray(edges).T for edges in levels.values()]
        self.closures = np.asarray(closures).T
        self.weights = np.asarray(weights)[None, :, None]
        self.offsets = offsets

    def whole(
        self, selected: Array, cell: Array, vectors: Callable[[Array, Array], Array]
    ) -> Array:
        """Reconstruct the declared molecules, excluding any drift references."""
        sites = selected[:, : len(self.indices)]
        whole = sites.copy()
        for parents, children in self.levels:
            bonds = vectors(sites[:, children] - sites[:, parents], cell)
            whole[:, children] = whole[:, parents] + bonds
        if self.closures.size:
            a, b = self.closures
            if not np.allclose(
                whole[:, b] - whole[:, a], vectors(sites[:, b] - sites[:, a], cell), atol=1e-6
            ):
                raise ValueError("inconsistent periodic bond cycle")
        return whole

    def annotate_snapshots(
        self, run: dict[str, Any], top: Any, vectors: Callable[[Array, Array], Array]
    ) -> None:
        """Expose the same per-frame bonded images used for COM, not a continuous path."""
        import hashlib

        from ase.data import chemical_symbols

        frames = run.get("indexed_snapshots")
        if not frames:
            return
        # GRO names alone are ambiguous. Only label atoms when the entire ordered
        # sequence agrees with explicit TOP elements bound to this trajectory.
        digest = run.get("openmm_binding", {}).get("atomic_numbers_sha256")
        numbers = [a.element.atomic_number if a.element else 0 for a in top.atoms]
        verified = (
            digest
            and all(0 < z < len(chemical_symbols) for z in numbers)
            and (hashlib.sha256(bytes(numbers)).hexdigest() == digest)
        )
        ends = [*self.offsets[1:], len(self.indices)]
        for frame in frames:
            xyz = np.asarray(frame["xyz_nm"], dtype=float)[None, self.indices]
            whole = self.whole(xyz, np.asarray(frame["cell_nm"])[None], vectors)[0]
            molecules = []
            for start, stop in zip(self.offsets, ends, strict=True):
                ids = self.indices[start:stop]
                item = dict(particle_ids=ids, positions_nm=whole[start:stop].tolist())
                if verified:
                    item["symbols"] = [chemical_symbols[numbers[i]] for i in ids]
                molecules.append(item)
            frame["whole_molecules"] = molecules

    def sample(
        self, selected: Array, cell: Array, vectors: Callable[[Array, Array], Array]
    ) -> Array:
        """Input and output end with any unmodified atomic drift references."""
        whole = self.whole(selected, cell, vectors)
        centers = np.add.reduceat(whole * self.weights, self.offsets, axis=1)
        return np.concatenate((centers, selected[:, len(self.indices) :]), axis=1)


def expand_blocks(
    blocks: list[dict[str, Any]], atoms: int, *, anchor: int | None = None
) -> Iterable[dict[str, Any]]:
    """Resolve zero-based local templates without storing a graph per molecule in receipts."""
    previous_stop = 0
    for block in blocks:
        count, start = block["count"], block["start_index"]
        masses = block["masses_da"]
        virtual = block.get("virtual_sites_local", [])
        size = len(masses) + len(virtual)
        if (
            not masses
            or virtual != sorted(set(virtual))
            or any(type(i) is not int or not 0 <= i < size for i in virtual)
        ):
            raise ValueError("require ordered virtual site offsets and at least one massive atom")
        massive = set(range(size)).difference(virtual)
        stop = start + size * count
        if count < 1 or size < 1 or not previous_stop <= start < stop <= atoms:
            raise ValueError("require ordered nonoverlapping molecular blocks within topology")
        previous_stop = stop
        bonds = block["bonds"]
        instances = range(start, stop, size)
        if anchor is not None:
            # At most one complete graph for a single fit, even in a solvent box.
            offset = start + ((anchor - start) // size) * size
            instances = range(offset, offset + 1) if start <= anchor < stop else range(0)
        if len(massive) == 1 and not bonds:
            local = next(iter(massive))
            for i in instances:
                yield dict(atom_index=i + local, masses_da=masses)
        elif {a for edge in bonds for a in edge} == massive:
            for i in instances:
                yield dict(bonds=[[i + a, i + b] for a, b in bonds], masses_da=masses)
        else:
            raise ValueError("molecular block bonds must span exactly the local atom indices")


def select_sites(
    direction: dict[str, Any] | None,
    centers: MolecularCenters | None,
    default: list[int],
    atoms: int,
    width: int,
    lag: int | None,
    tick: float | None,
) -> tuple[list[int], list[int]]:
    tracers = (direction or {}).get("mobile_atoms", default)
    if centers is not None:
        tracers = centers.indices
    drift = direction.get("drift_atoms", []) if direction is not None else []
    if direction is not None:
        if lag is None or set(direction) - {"mobile_atoms", "drift_atoms", "fit_ps"}:
            raise ValueError("msd_directional requires msd_block_max_lag_frames and known options")
        if (
            not tracers
            or any(type(i) is not int or not 0 <= i < atoms for i in tracers)
            or len(set(tracers)) != len(tracers)
        ):
            raise ValueError("MSD mobile_atoms must be nonempty, valid and unique")
        if (
            len(set(drift)) != len(drift)
            or set(drift).intersection(tracers)
            or any(type(i) is not int or not 0 <= i < atoms for i in drift)
        ):
            raise ValueError(
                "MSD drift reference atoms must be valid, unique and disjoint from mobile atoms"
            )
        fit = direction.get("fit_ps")
        if fit is not None and (
            len(fit) != 2 or not np.isfinite(fit).all() or not 0 <= fit[0] < fit[1]
        ):
            raise ValueError("MSD fit_ps must contain increasing nonnegative times")
    msd_ids = tracers + drift
    positions = len(msd_ids) if centers is None else len(centers.offsets) + len(drift)
    if lag is not None and (
        tick or not 1 <= lag <= min(64, width - 1) or width * positions > 16384
    ):
        raise ValueError(
            "block MSD requires uniform sampling, lag < block_frames (max 64), and at most 16384 block atom positions or mass centers"
        )
    return tracers, msd_ids


def record_sites(
    block: dict[str, Any],
    options: dict[str, Any],
    stride: int,
    direction: dict[str, Any] | None,
    tracers: list[int],
    centers: MolecularCenters | None,
) -> None:
    block["source_stride"] = stride
    block["observable"] = "atom_self_msd"
    block["mobile_atom_indices"] = tracers
    block["mobile_selection"] = (
        "explicit" if "mobile_atoms" in (direction or {}) else "carbon_and_nitrogen"
    )
    if centers is not None:
        block.update(
            observable="molecular_com_self_msd",
            mobile_selection="molecule_centers",
        )
        group_key = "molecules" if "molecules" in options else "molecule_blocks"
        block[group_key] = options[group_key]
        component = block["directional"]
        component["origin_molecule_pairs_per_block"] = component.pop("origin_atom_pairs_per_block")


def summarize_sites(block: dict[str, Any], top: Any, symbols: list[str] | None = None) -> None:
    from .trajectory_sites import site_summary

    block["mobile_site_summary"] = site_summary(block["mobile_atom_indices"], top, symbols)
    if drift := block.get("directional", {}).get("drift_reference_atom_indices"):
        block["drift_site_summary"] = site_summary(drift,top,symbols)
    if "molecule_blocks" in block:
        # Ranges and local template order identify every index without
        # copying a long flat vector into each replica and curve.
        block.pop("mobile_atom_indices")
    block["interpretation"] = (
        "Equal weight per molecular center of mass. Bonds use nearest images at "
        "each saved frame before sampling. Verify whole molecules and their masses."
        if block["observable"] == "molecular_com_self_msd"
        else "Equally weighted atomic sites, not molecular centers of mass. "
        "Hydrogen displacements include molecular rotation and internal vibrations. "
        "Check topology names, drift and diffusion regime before interpretation."
    )
