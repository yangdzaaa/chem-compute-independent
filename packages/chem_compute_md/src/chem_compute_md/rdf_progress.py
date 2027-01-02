"""Recover shell exposure and coordination at verified bulk-RDF checkpoints."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot
from numpy.typing import NDArray

from .bias_report import _style
from .bulk_rdf import curves
from .trajectory_state import load_checkpoint

SCOPE = (
    "Cumulative estimates at recorded segment ends, not instantaneous observations or independent repeats. "
    "g(r) uses the requested shell; coordination counts through its upper edge. "
    "Frame weights count selected frames. Elapsed weights hold the previous frame through the next timestamp, including across boundaries. "
    "No extrapolation or interpolation of missing checkpoints. shared_geometry_prefixes reports "
    "the longest matching checkpoint (at least two ordered coordinate and cell samples). "
    "It does not establish shared files, clocks, temperatures or replica independence."
)


def _series(
    run: JsonDict, state: JsonDict, shell: list[float], weighting: str,
    prefixes: set[tuple[int, str]] | None = None,
) -> JsonDict:
    radial = run["rdf"]
    if (
        state["sampled_geometry_sha256"] != run["sampled_geometry_sha256"]
        or state["selected"] != run["frames"]
        or state["observables"]["hist"] != radial["pair_counts"]
    ):
        raise ValueError("RDF checkpoint and profile observations disagree")
    edges = radial["edges_nm"]
    if not 0 <= shell[0] < shell[1] or any(edge not in edges for edge in shell):
        raise ValueError("use two increasing measured RDF edges for the requested shell")
    lo, hi = map(edges.index, shell)
    nref = len(radial["reference"])
    pairs = radial["ordered_pairs_per_frame"]
    elapsed = weighting == "elapsed"
    if elapsed and not radial.get("elapsed"):
        raise ValueError("elapsed RDF history needs measured time exposure")

    def describe(values: NDArray[np.float64]) -> JsonDict:
        weight, exposure, inside, within = values
        estimate = curves(shell, [inside], pairs, nref, exposure, weight)
        return dict(
            weight=float(weight),
            g_r=estimate["g_r"][0],
            coordination=float(within / (weight * nref)),
        )

    total = len(state["segments"])
    previous: NDArray[np.float64] | None = np.zeros(4)
    points = []
    spans = state.get("segment_times_ps")
    for i, segment in enumerate(state["segments"]):
        row: JsonDict = dict(
            index=i, end_ps=(spans[i] if spans else segment)[-1], overlap_removed=segment[0]
        )
        points.append(row)
        checkpoint = state["checkpoints"].get(str(i + 1))
        if i == total - 1:
            current = state
        elif checkpoint is not None:
            current = json.loads(checkpoint)
        else:
            row.update(status="checkpoint_unavailable")
            previous = None
            continue
        frames = current["selected"]
        # The digest chains all retained coordinate/cell pairs, not just this endpoint.
        # A single common starting structure does not identify a shared trajectory.
        digest = current.get("sampled_geometry_sha256")
        if prefixes is not None and frames >= 2 and isinstance(digest, str) and len(digest) == 64:
            prefixes.add((frames, digest))
        row["selected_frames"] = frames
        stats = current["observables"]
        if not frames:
            row.update(status="no_selected_frames")
            previous = np.zeros(4)
            continue
        if elapsed:
            integral = stats["rdf_elapsed"]["integral"]
            counts, exposure = integral[:-1], integral[-1]
            clock = current["elapsed"]
            weight = clock["last_time"] - clock["first_time"]
        else:
            counts, exposure = stats["hist"], stats["inverse_volume"]
            weight = frames
        values = np.array([weight, exposure, sum(counts[lo:hi]), sum(counts[:hi])], dtype=float)
        if not weight:
            row.update(status="zero_duration")
        elif previous is not None and weight == previous[0]:
            row.update(status="no_selected_frames")
        else:
            row.update(status="ok", cumulative=describe(values))
            if previous is not None:
                row["increment"] = describe(values - previous)
        previous = values
    return dict(seed=run.get("seed"), points=points)


def recover(
    sources: list[JsonDict], file: Callable[[str], Path], shell: list[float], weighting: str
) -> tuple[list[JsonDict], list[JsonDict]]:
    from .interface_report import saved_results

    profiles = []
    histories = []
    segments = 0
    members = 0
    seen: list[tuple[str, JsonDict, set[tuple[int, str]]]] = []
    for source in sources:
        (manifest,) = saved_results([source], file, kind="RDF manifest")
        if (
            manifest.get("schema_version") != "chem.compute.md.interface-report.v1"
            or manifest.get("detail") != "rdf"
            or len(manifest["conditions"]) != 1
            or not manifest.get("resume_file")
        ):
            raise ValueError(
                "RDF progress requires each original report manifest with save_resume_state"
            )
        base = Path(source["path"]).parent
        digests = manifest["file_sha256"]
        if (
            digests["resume-state.json"] != manifest["resume_file"]["sha256"]
            or digests["profile-0.json"] != manifest["conditions"][0]["profile_sha256"]
        ):
            raise ValueError("RDF checkpoint and profile digests disagree with manifest")
        (profile,) = saved_results(
            [dict(path=str(base / "profile-0.json"), sha256=digests["profile-0.json"])], file
        )
        if profile.get("detail") != "rdf" or not profile.get("replicas"):
            raise ValueError("expected bulk RDF observations")
        state = load_checkpoint(file(str(base / "resume-state.json")), digests["resume-state.json"])
        if len(profile["replicas"]) != (1 if "state_sha256" in state else len(state)):
            raise ValueError("RDF checkpoint and profile seeds disagree")
        runs = []
        for run in profile["replicas"]:
            member = state if "state_sha256" in state else state[str(run["seed"])]
            members += 1
            segments += len(member["segments"])
            if members > 16 or segments > 4096:
                raise ValueError("compare at most 16 RDF runs and 4096 segments")
            prefixes: set[tuple[int, str]] = set()
            series = _series(run, member, shell, weighting, prefixes)
            label = source["label"].strip()
            for previous_label, previous, keys in seen:
                if shared := prefixes & keys:
                    count = max(shared)[0]
                    series.setdefault("shared_geometry_prefixes", []).append(
                        dict(label=previous_label, seed=previous["seed"], frames=count)
                    )
                    previous.setdefault("shared_geometry_prefixes", []).append(
                        dict(label=label, seed=series["seed"], frames=count)
                    )
            seen.append((label, series, prefixes))
            runs.append(series)
        histories.append(dict(shell_nm=shell, weighting=weighting, runs=runs, scope=SCOPE))
        profiles.append(profile)
        del state, member
    return profiles, histories


def artifacts(rows: list[JsonDict]) -> list[tuple[str, bytes]]:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        [
            "condition",
            "weighting",
            "weight_unit",
            "left_nm",
            "right_nm",
            "seed",
            "segment",
            "end_ps",
            "overlap_removed",
            "status",
            "selected_frames",
            "cumulative_weight",
            "cumulative_g_r",
            "cumulative_coordination",
            "increment_weight",
            "increment_g_r",
            "increment_coordination",
            "shared_geometry_prefixes",
        ]
    )
    datasets = []
    for condition in rows:
        for run in condition["rdf_progress"]["runs"]:
            seed = run["seed"]
            label = condition["label"] + (f" (seed {seed})" if seed is not None else "")
            datasets.append((label, run["points"]))
            for row in run["points"]:
                writer.writerow(
                    [
                        condition["label"],
                        condition["weighting"],
                        "ps" if condition["weighting"] == "elapsed" else "frames",
                        *condition["rdf_progress"]["shell_nm"],
                        seed,
                        row["index"],
                        row["end_ps"],
                        row["overlap_removed"],
                        row["status"],
                        row.get("selected_frames"),
                        *[
                            row.get(metric, {}).get(key)
                            for metric in ("cumulative", "increment")
                            for key in ("weight", "g_r", "coordination")
                        ],
                        json.dumps(run.get("shared_geometry_prefixes", []), ensure_ascii=False),
                    ]
                )
    name = "rdf-progress.csv"
    data = stream.getvalue().encode()
    files = [(name, data)]
    low, high = rows[0]["rdf_progress"]["shell_nm"]
    for key, title in [
        ("g_r", f"Shell g(r), {low:g} to {high:g} nm"),
        ("coordination", f"Coordination to {high:g} nm"),
    ]:
        slug = f"progress-{key}"
        plot = ScientificPlot.model_validate(
            dict(
                figure_id=slug,
                title=f"{title} ({rows[0]['weighting']})",
                kind="scatter",
                x_axis=dict(label="Segment end", unit="ps"),
                y_axis=dict(label="Cumulative " + key, unit="1"),
                style=_style() | dict(show_legend=len(datasets) <= 9),
                datasets=[
                    dict(
                        dataset_id=f"run-{i}",
                        label=label,
                        x_unit="ps",
                        y_unit="1",
                        style=dict(marker="circle", marker_size_pt=5, width_pt=0),
                        points=[
                            dict(
                                x=row["end_ps"],
                                y=row["cumulative"][key],
                                point_id=f"segment-{row['index']}",
                            )
                            for row in points
                            if "cumulative" in row
                        ],
                        source=dict(
                            engine="md_analysis_interface",
                            source_sha256=hashlib.sha256(data).hexdigest(),
                            source_ref=dict(file=name, column=f"cumulative_{key}"),
                            data_note=SCOPE,
                        ),
                    )
                    for i, (label, points) in enumerate(datasets)
                ],
            )
        )
        files.extend(
            [
                (slug + ".plot.json", plot.model_dump_json().encode()),
                (slug + ".png", render_plot(plot, dpi=160)),
            ]
        )
    return files
