"""Keep observed per-frame and per-site rigid fits separate across trajectories."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Iterator

import numpy as np
from chem_compute_core.runtime_support import JsonDict
from chem_compute_core.scientific_plot import ScientificPlot
from chem_compute_core.scientific_plot_render import render_plot

from .bias_report import _style
from .openmm_thermo_report import _display

SCOPE = (
    "Equal atom weights. Each trajectory uses its own first retained frame for the fit. "
    "RMSF is about the fitted frame mean, not time-weighted. No pooled errors. "
    "Verify atom identity across topologies. First-atom minimum images can fold long chains."
)


def capture(run: JsonDict) -> JsonDict:
    aligned = run.get("aligned", {})
    ids = aligned.get("indices")
    policy = aligned.get("image_policy")
    if (
        policy not in ("bond_graph", "first_atom_minimum_image")
        or not isinstance(ids, list)
        or len(ids) < 3
        or any(type(i) is not int or i < 0 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("need full alignment with image_policy and distinct fit atoms")
    times = np.asarray(run.get("time_ps"), float)
    rmsd = np.asarray(aligned.get("rmsd_nm"), float)
    rmsf = np.asarray(aligned.get("rmsf_nm"), float)
    if (
        times.shape != (run["frames"],)
        or len(times) < 2
        or not np.isfinite(times).all()
        or not (np.diff(times) > 0).all()
        or rmsd.shape != times.shape
        or rmsf.shape != (len(ids),)
        or not np.isfinite(rmsd).all()
        or not np.isfinite(rmsf).all()
        or (rmsd < 0).any()
        or (rmsf < 0).any()
    ):
        raise ValueError("need all physical alignment times, RMSD frames and RMSF sites")
    return dict(
        time_ps=times.tolist(),
        aligned=dict(
            indices=ids, image_policy=policy, rmsd_nm=rmsd.tolist(), rmsf_nm=rmsf.tolist()
        ),
    )


def describe(run: JsonDict) -> JsonDict:
    fit = run["aligned"]
    frame = int(np.argmax(fit["rmsd_nm"]))
    site = int(np.argmax(fit["rmsf_nm"]))
    return dict(
        reference_ps=run["time_ps"][0],
        image_policy=fit["image_policy"],
        atoms=len(fit["indices"]),
        max_rmsd_nm=fit["rmsd_nm"][frame],
        max_rmsd_frame=frame,
        max_rmsd_time_ps=run["time_ps"][frame],
        max_rmsf_nm=fit["rmsf_nm"][site],
        max_rmsf_atom=fit["indices"][site],
    )


def artifacts(traces: list[tuple[str, JsonDict]]) -> Iterator[tuple[str, bytes]]:
    for key, axis, unit in (("rmsd", "time_ps", "ps"), ("rmsf", "atom_index", "1")):
        column = key + "_nm"
        filename = key + ".csv"
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(
            ["condition", "seed", "image_policy", "reference_ps", "ordinal", axis, column]
        )
        datasets: list[JsonDict] = []
        for i, (condition, run) in enumerate(traces):
            seed = run.get("seed")
            fit = run["aligned"]
            times = run["time_ps"]
            x = times if key == "rmsd" else fit["indices"]
            y = fit[column]
            writer.writerows(
                [condition, seed, fit["image_policy"], times[0], j, a, b]
                for j, (a, b) in enumerate(zip(x, y, strict=True))
            )
            # Preserve selection order in the table. Reduce the display in physical x order.
            order = np.argsort(x)
            display = order[_display(np.asarray(y)[order])]
            sampled = len(display) < len(y)
            datasets.append(
                dict(
                    dataset_id=f"run-{i}",
                    label=condition if seed is None else f"{condition} / seed {seed}",
                    x_unit=unit,
                    y_unit="nm",
                    style=dict(marker="circle", marker_size_pt=4, width_pt=0),
                    points=[dict(x=x[j], y=y[j], point_id=f"row-{j}") for j in display],
                    source=dict(
                        engine="md_analysis_interface",
                        source_ref=dict(
                            file=filename,
                            column=column,
                            condition=condition,
                            seed="" if seed is None else str(seed),
                        ),
                        data_status="sampled" if sampled else "complete",
                        data_note=SCOPE
                        + (
                            " Display retains endpoints and local extrema. Complete CSV."
                            if sampled
                            else ""
                        ),
                    ),
                )
            )
        data = stream.getvalue().encode()
        digest = hashlib.sha256(data).hexdigest()
        for dataset in datasets:
            dataset["source"]["source_sha256"] = digest
        plot = ScientificPlot.model_validate(
            dict(
                figure_id=key,
                title=f"Aligned {key.upper()} by run",
                kind="scatter",
                x_axis=dict(
                    label="Trajectory time" if key == "rmsd" else "Atom index (zero-based)",
                    unit=unit,
                ),
                y_axis=dict(label=key.upper(), unit="nm"),
                style=_style() | dict(show_legend=len(datasets) <= 9),
                datasets=datasets,
            )
        )
        yield filename, data
        yield key + ".plot.json", plot.model_dump_json().encode()
        yield key + ".png", render_plot(plot, dpi=160)
