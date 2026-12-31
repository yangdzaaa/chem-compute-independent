"""Directed vector moments per signed surface layer, retaining the actual exposure."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .double_layer import _bins
from .interface_profile_statistics import Record, _merge_indices

Array = NDArray[np.float64]


class BondedPairs:
    """Compile only the declared molecules joining an orientation's two endpoints."""

    def __init__(self, pairs: list[list[int]], molecules: list[Record], atoms: int):
        from .interface import _molecule_graphs
        from .msd_sites import MolecularCenters

        self.groups: list[list[int]] = []
        self.locations: list[tuple[int, int, int]] = []
        candidates: dict[int, list[tuple[int, int]]] = {}
        for k, (a, b) in enumerate(pairs):
            candidates.setdefault(a, []).append((k, b))

        def selected() -> Iterator[tuple[list[int], Array, Any]]:
            offset = 0
            for ids, masses, graph in _molecule_graphs(molecules, atoms):
                self.groups.append(ids)
                hits = [(k, a, b) for a in ids for k, b in candidates.get(a, []) if b in graph]
                if hits:
                    lookup = {atom: offset + i for i, atom in enumerate(ids)}
                    self.locations.extend((k, lookup[a], lookup[b]) for k, a, b in hits)
                    yield ids, masses, graph
                    offset += len(ids)

        self.centers = MolecularCenters(selected())
        self.digest = hashlib.sha256(
            json.dumps(
                [m["bonds"] if "bonds" in m else m["atom_index"] for m in molecules]
            ).encode()
        ).digest()
        self.policy = dict(
            bond_graph_pairs=len(self.locations),
            minimum_image_pairs=len(pairs) - len(self.locations),
        )

    def apply(self, displacement: Array, xyz: Array, cell: Array, vectors: Any) -> None:
        if not self.locations:
            return
        whole = self.centers.whole(xyz[:, self.centers.indices], cell, vectors)
        pairs, left, right = zip(*self.locations, strict=True)
        displacement[:, pairs] = whole[:, right] - whole[:, left]


def accumulate(
    stats: Record, edges: Array, heights: Array, cos: Array, times: Array | None
) -> None:
    """Left-hold each pair's layer and cosine until the next selected observation."""
    bins = _bins(heights, edges).ravel() + 1

    def hist(weights: Any) -> NDArray[Any]:
        return np.bincount(bins, weights=weights, minlength=len(edges) + 1)[1:-1]

    for key, weights in (("count", None), ("sum", cos.ravel())):
        stats[key] = (np.asarray(stats.get(key, 0)) + hist(weights)).tolist()
    if times is None:
        return
    elapsed = stats.setdefault("orientation_elapsed", {})
    dt = np.repeat(np.diff(times, append=times[-1]), heights.shape[1])
    last_bins = bins[-heights.shape[1] :]
    for key, weights, last in (("site_ps", dt, None), ("cos_ps", dt * cos.ravel(), cos[-1])):
        values = hist(weights)
        if "time_ps" in elapsed:
            values += np.asarray(elapsed[key]) + (times[0] - elapsed["time_ps"]) * np.asarray(
                elapsed["last_" + key]
            )
        elapsed[key] = values.tolist()
        elapsed["last_" + key] = np.bincount(last_bins, weights=last, minlength=len(edges) + 1)[
            1:-1
        ].tolist()
    elapsed["time_ps"] = float(times[-1])


def publish(stats: Record, result: Record, pairs: list[list[int]]) -> None:
    stats_out = dict(
        pairs=pairs,
        pair_frames=stats["count"],
        sum_cos=stats["sum"],
        vectors=result.get(
            "orientation_vectors", dict(bond_graph_pairs=0, minimum_image_pairs=len(pairs))
        ),
    )
    result["orientation_observations"] = stats_out
    if "orientation_elapsed" in stats:
        timed = stats["orientation_elapsed"]
        stats_out.update(site_ps=timed["site_ps"], cos_ps=timed["cos_ps"])
        result["orientation_time_cos_normal"] = [
            x / w if w else None for x, w in zip(timed["cos_ps"], timed["site_ps"], strict=True)
        ]


def summarize(rows: list[Record], edges: Array, target: Array, weighting: str) -> None:
    """Coarsen raw moments, not layer means. No exchange of exposure across seeds."""
    indices = _merge_indices(edges, target)
    elapsed = weighting == "elapsed"
    weight = "site_ps" if elapsed else "pair_frames"
    moment = "cos_ps" if elapsed else "sum_cos"
    for row in rows:
        obs = row["orientation_observations"]
        if weight not in obs:
            raise ValueError("elapsed orientation requires saved time support")
        counts, sums = (np.asarray(obs[k], dtype=float) for k in (weight, moment))
        if (
            counts.shape != (len(edges) - 1,)
            or counts.shape != sums.shape
            or not np.isfinite([counts, sums]).all()
            or (counts < 0).any()
            or np.any(np.abs(sums) > counts * (1 + 1e-10) + 1e-12)
            or (not elapsed and np.any(counts != np.floor(counts)))
        ):
            raise ValueError("invalid saved orientation moments")
        counts, sums = (np.add.reduceat(v, indices) for v in (counts, sums))
        row["orientation"] = dict(
            support=counts.tolist(),
            support_unit="pair ps" if elapsed else "pair frames",
            sum_cos=sums.tolist(),
            cos_normal=[float(x / w) if w else None for x, w in zip(sums, counts, strict=True)],
        )
        row.pop("orientation_observations")


def files(rows: list[Record]) -> list[tuple[str, bytes]]:
    from chem_compute_core.scientific_plot_render import render_plot

    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(
        [
            "condition",
            "seed",
            "left_nm",
            "right_nm",
            "support",
            "support_unit",
            "sum_cos",
            "cos_normal",
        ]
    )
    datasets = []
    for i, row in enumerate(rows):
        edges = row["edges_nm"]
        for j, run in enumerate(row["runs"]):
            data = run.get("orientation")
            if data is None:
                continue
            seed = run.get("seed")
            points = []
            for k, value in enumerate(data["cos_normal"]):
                writer.writerow(
                    [
                        row["label"],
                        seed,
                        edges[k],
                        edges[k + 1],
                        data["support"][k],
                        data["support_unit"],
                        data["sum_cos"][k],
                        value,
                    ]
                )
                if value is not None:
                    points.append(
                        dict(x=(edges[k] + edges[k + 1]) / 2, y=value, point_id=f"bin-{k}")
                    )
            if points:
                datasets.append(
                    dict(
                        dataset_id=f"condition-{i}-run-{j}",
                        label=row["label"] + (f" (seed {seed})" if seed is not None else ""),
                        x_unit="nm",
                        y_unit="1",
                        points=points,
                        style=dict(marker="circle", width_pt=0, marker_size_pt=5),
                        source=dict(
                            engine="md_analysis_interface",
                            source_sha256=row["profile_sha256"],
                            source_ref=dict(file=row["profile_file"], replica=str(j)),
                            data_note="Directed vectors binned at first atom. Empty layers omitted.",
                        ),
                    )
                )
    outputs = [("orientation.csv", table.getvalue().encode())]
    if datasets:
        from chem_compute_core.scientific_plot import ScientificPlot

        from .bias_report import _style

        plot = ScientificPlot.model_validate(
            dict(
                figure_id="orientation",
                kind="scatter",
                title=f"Directed orientation ({rows[0]['weighting']})",
                x_axis=dict(label="Signed surface distance", unit="nm"),
                y_axis=dict(label="Mean cosine to surface normal", unit="1", bounds=[-1, 1]),
                datasets=datasets,
                style=_style() | dict(show_legend=len(datasets) <= 9),
            )
        )
        outputs.extend(
            [
                ("orientation.plot.json", plot.model_dump_json().encode()),
                ("orientation.png", render_plot(plot, dpi=160)),
            ]
        )
    return outputs
