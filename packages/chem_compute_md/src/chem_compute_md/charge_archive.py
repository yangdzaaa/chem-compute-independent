"""Reopen signed slab charge averages on their recorded integration support."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from collections.abc import Callable

import numpy as np
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot

from .interface_profile_statistics import Record, Vector, _merge, _merge_indices


def reduce_charge(run: Record, edges: Vector, target: Vector, weighting: str) -> None:
    raw = run.pop("charge_profile")
    profile = raw["elapsed"] if weighting == "elapsed" else raw
    if not profile or profile["integration_edges_nm"] != edges.tolist():
        raise ValueError("charge comparison requires the measured weighting and layer edges")
    density = np.asarray(profile["density_e_nm3"], dtype=float)
    cumulative = np.asarray(profile["cumulative_e_nm2"], dtype=float)
    if (
        density.shape != np.diff(edges).shape
        or cumulative.shape != edges.shape
        or not np.isfinite(density).all()
        or not np.isfinite(cumulative).all()
        or cumulative[0] != 0
        or not np.allclose(np.diff(cumulative), density * np.diff(edges), atol=1e-10, rtol=1e-8)
    ):
        raise ValueError("inconsistent signed density and cumulative areal charge")
    indices = np.r_[_merge_indices(edges, target), len(edges) - 1]
    selected = dict(profile)
    selected.pop("elapsed", None)
    selected.update(
        integration_edges_nm=target.tolist(),
        density_e_nm3=_merge(density, edges, target).tolist(),
        cumulative_e_nm2=cumulative[indices].tolist(),
        weighting=weighting,
    )
    if "time_dependent_charge" in raw:
        selected["time_dependent_charge"] = raw["time_dependent_charge"]
    # An existing edge has its own measured uncertainty; a wider layer
    # needs covariance not stored in the individual layer errors.
    for key, axis in (
        ("density_block_sem_e_nm3", density),
        ("cumulative_block_sem_e_nm2", cumulative),
    ):
        values = profile.get(key)
        selected[key] = None
        if values is None or run.get("pending_frames") or weighting == "elapsed":
            continue
        errors = np.asarray(values, dtype=float)
        if errors.shape != axis.shape or not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("invalid charge profile block errors")
        if axis is cumulative:
            selected[key] = errors[indices].tolist()
        elif np.array_equal(edges, target):
            selected[key] = errors.tolist()
    run["charge_profile"] = selected


def files(
    rows: list[Record], plot: Callable[[list[Record], str], ScientificPlot]
) -> list[tuple[str, bytes]]:
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(
        [
            "condition",
            "seed",
            "weighting",
            "left_nm",
            "right_nm",
            "density_e_nm3",
            "density_block_sem_e_nm3",
            "cumulative_left_e_nm2",
            "cumulative_right_e_nm2",
            "cumulative_right_block_sem_e_nm2",
            "profile_sha256",
        ]
    )
    traces = []
    groups: dict[float, list[Record]] = defaultdict(list)
    for row in rows:
        edges = row["edges_nm"]
        for run in row["runs"]:
            if "charge_profile" not in run:
                continue
            profile = run["charge_profile"]
            seed = run.get("seed")
            trace = dict(
                label=row["label"] + (f" (seed {seed})" if seed is not None else ""),
                edges_nm=edges,
                weighting=row["weighting"],
                profile_file=row["profile_file"],
                profile_sha256=row["profile_sha256"],
            )
            for field in ("density", "cumulative"):
                unit = "e_nm3" if field == "density" else "e_nm2"
                key = f"{field}_{unit}"
                errors = profile[f"{field}_block_sem_{unit}"]
                trace[key] = dict(
                    mean=profile[key],
                    sem=errors or [None] * len(profile[key]),
                    sem_kind="block" if errors else "unavailable",
                )
            for k, value in enumerate(profile["density_e_nm3"]):
                writer.writerow(
                    [
                        row["label"],
                        seed,
                        row["weighting"],
                        edges[k],
                        edges[k + 1],
                        value,
                        trace["density_e_nm3"]["sem"][k],
                        *profile["cumulative_e_nm2"][k : k + 2],
                        trace["cumulative_e_nm2"]["sem"][k + 1],
                        row["profile_sha256"],
                    ]
                )
            traces.append(trace)
            groups[edges[0]].append(trace)
    if not traces:
        return []
    outputs = [("charge.csv", table.getvalue().encode())]
    # The left boundary sets the integration constant. Never superimpose
    # cumulative profiles with different origins as though their zeros agree.
    for i, series in enumerate([traces, *groups.values()]):
        key = "cumulative_e_nm2" if i else "density_e_nm3"
        slug = ("charge-cumulative" if i else "charge-density") + (
            f"-{i}" if i and len(groups) > 1 else ""
        )
        figure = plot(series, key)
        outputs.extend(
            [
                (slug + ".plot.json", figure.model_dump_json().encode()),
                (slug + ".png", render_plot(figure, dpi=160)),
            ]
        )
    return outputs
