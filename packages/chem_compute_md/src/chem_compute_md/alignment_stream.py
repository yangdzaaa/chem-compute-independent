"""Rigid fit with a fixed first frame. Retain RMSD observations, not the coordinate history."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
from chem_compute_core.runtime_support import JsonDict

from .msd_sites import Array, MolecularCenters

SCOPE = (
    "Equal atom weights. Each trajectory uses its own first retained frame for the fit. "
    "RMSF is about the fitted frame mean, not time-weighted. No pooled errors. "
    "Verify atom identity across topologies. First-atom minimum images can fold long chains."
)


def fit_batch(whole: Array, reference: Array | None = None) -> tuple[Array, Array]:
    from scipy.spatial.transform import Rotation

    centered = whole - whole.mean(axis=1, keepdims=True)
    if not np.isfinite(centered).all() or np.any(np.linalg.matrix_rank(centered) < 2):
        raise ValueError("alignment needs noncollinear atoms")
    if reference is None:
        reference = centered[0]
    fitted = np.array([Rotation.align_vectors(reference, row)[0].apply(row) for row in centered])
    return reference, fitted


class StreamFit:
    def __init__(
        self, ids: list[int], atoms: int, groups: Iterable[tuple[list[int], Array, Any]]
    ) -> None:
        fit = set(ids)
        if (
            len(fit) < 3
            or len(fit) != len(ids)
            or any(type(i) is not int or not 0 <= i < atoms for i in ids)
        ):
            raise ValueError("alignment needs at least three valid unique atom indices")
        self.ids = ids
        self.graph = None
        for group in groups:
            if fit.issubset(group[0]):
                self.graph = MolecularCenters([group])
                position = {atom: i for i, atom in enumerate(group[0])}
                self.local = [position[i] for i in ids]

    def observe(
        self,
        state: JsonDict,
        coords: Array,
        cell: Array,
        t: Array,
        vectors: Callable[[Array, Array], Array],
    ) -> None:
        if self.graph is not None:
            sites = coords[:, self.graph.indices].astype(float)
            whole = self.graph.whole(sites, cell, vectors)[:, self.local]
        else:
            sites = coords[:, self.ids].astype(float)
            whole = vectors(sites - sites[:, :1], cell)
        target = np.asarray(state["reference"]) if state else None
        reference, fitted = fit_batch(whole, target)
        if not state:
            state.update(
                reference=reference.tolist(),
                first=fitted[0].tolist(),
                time_ps=[],
                rmsd_nm=[],
                mean=np.zeros_like(reference).tolist(),
                m2=np.zeros(len(reference)).tolist(),
            )
        n = len(state["time_ps"])
        m = len(t)
        mean = np.asarray(state["mean"])
        batch = fitted.mean(axis=0)
        delta = batch - mean
        # Parallel variance combination, retaining only the trace per atom.
        m2 = np.asarray(state["m2"]) + ((fitted - batch) ** 2).sum(axis=(0, 2))
        m2 += (delta**2).sum(axis=1) * (n * m / (n + m))
        state["mean"] = (mean + delta * (m / (n + m))).tolist()
        state["m2"] = m2.tolist()
        state["time_ps"].extend(t.tolist())
        state["rmsd_nm"].extend(
            np.sqrt(((fitted - state["first"]) ** 2).sum(axis=2).mean(axis=1)).tolist()
        )

    def finish(self, state: JsonDict, frames: int) -> JsonDict:
        if len(state["time_ps"]) != frames or len(state["rmsd_nm"]) != frames:
            raise ValueError("incomplete alignment checkpoint")
        return dict(
            time_ps=state["time_ps"],
            aligned=dict(
                indices=self.ids,
                image_policy="bond_graph" if self.graph else "first_atom_minimum_image",
                rmsd_nm=state["rmsd_nm"],
                rmsf_nm=np.sqrt(np.asarray(state["m2"]) / frames).tolist(),
            ),
            limitations=SCOPE,
        )
