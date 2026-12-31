"""Select one measured D-H-A triple without pooling origins or filling missing lags."""

from __future__ import annotations

import csv
import io
import math

from chem_compute_core.scientific_plot_render import render_plot

from .hbond_dynamics import combine
from .interface_profile_statistics import Record
from .msd_report import lag_plot

_CURVES = {
    "continuous_survival": "Continuous survival",
    "intermittent_correlation": "Intermittent correlation",
}


def _validate(run: Record, bond: Record) -> None:
    duration = run["observed_duration_ps"]
    exposure = bond["site_time_ps"]
    occupancy = bond["time_occupancy"]
    if not (math.isfinite(duration) and 0 <= exposure <= duration + 1e-9 and duration >= 0) or (
        not math.isclose(exposure / duration, occupancy)
        if duration
        else occupancy is not None or exposure
    ):
        raise ValueError("inconsistent hydrogen occupancy or exposure")
    if "lag_correlations" not in bond:
        return
    lags = bond["lag_correlations"]
    tick = run["sampling_tick_ps"]
    counts = lags["occupied_origins"]
    if not counts or not 0 < tick < math.inf or not 0 <= counts[0] <= run["frames"]:
        raise ValueError("invalid hydrogen lag support")
    series = zip(lags["lag_ps"], counts, *(lags[k] for k in _CURVES), strict=True)
    for k, (lag, n, a, b) in enumerate(series):
        if lag != k * tick or type(n) is not int or not 0 <= n <= counts[0]:
            raise ValueError("invalid hydrogen lag or origin count")
        if n == 0:
            if a is not None or b is not None:
                raise ValueError("probability without occupied origins")
        elif not (
            0 <= a <= b <= 1
            and (k or a == 1)
            and all(math.isclose(v * n, round(v * n), rel_tol=0, abs_tol=1e-7) for v in (a, b))
        ):
            raise ValueError("invalid hydrogen survival or rebinding probability")


def select_bond(summary: Record, runs: list[Record], triple: list[int] | None) -> Record:
    selected = []
    for row, run in zip(summary["runs"], runs, strict=True):
        bonds = run["hydrogen_residence"]
        if triple is None:
            if len(bonds) != 1:
                raise ValueError(
                    "specify profile_hydrogen_triple when multiple bonds were measured"
                )
            triple = bonds[0]["triple"]
        matches = [b for b in bonds if b["triple"] == triple]
        if (
            len(matches) != 1
            or len(triple) != 3
            or len(set(triple)) != 3
            or any(type(i) is not int or i < 0 for i in triple)
        ):
            raise ValueError("need one measured D-H-A triple matching profile_hydrogen_triple")
        bond = matches[0]
        _validate(run, bond)
        row["hydrogen_residence"] = bond
        if row["hydrogen_network"]["geometry"] != runs[0]["hydrogen_network"]["geometry"]:
            raise ValueError("different hydrogen geometry criteria within a replica group")
        selected.append(dict(detail="hydrogen", hydrogen_residence=matches))
    return dict(summary, detail="hydrogen", triple=triple, hydrogen_dynamics=combine(selected))


def hydrogen_files(rows: list[Record]) -> list[tuple[str, bytes]]:
    table = io.StringIO(newline="")
    lags = io.StringIO(newline="")
    summary = csv.writer(table)
    curves = csv.writer(lags)
    keys = ["condition", "seed", "donor", "hydrogen", "acceptor"]
    fields = [
        "site_time_ps",
        "time_occupancy",
        "left_censored",
        "right_censored",
        "mean_complete_residence_ps",
    ]
    summary.writerow([*keys, "observed_duration_ps", *fields, "lower_ps", "upper_ps"])
    curves.writerow([*keys, "lag_ps", "occupied_origins", *_CURVES])
    datasets: dict[str, list[Record]] = {k: [] for k in _CURVES}
    has_lags = False
    for i, row in enumerate(rows):
        for j, run in enumerate(row["runs"]):
            bond = run["hydrogen_residence"]
            seed = run.get("seed")
            identity = [row["label"], seed, *bond["triple"]]
            bounds = bond["mean_complete_residence_bounds_ps"] or [None, None]
            summary.writerow(
                [*identity, run["observed_duration_ps"], *(bond[k] for k in fields), *bounds]
            )
            if "lag_correlations" not in bond:
                continue
            has_lags = True
            series = bond["lag_correlations"]
            for k, t in enumerate(series["lag_ps"]):
                curves.writerow(
                    [
                        *identity,
                        t,
                        series["occupied_origins"][k],
                        *(series[name][k] for name in _CURVES),
                    ]
                )
            for name in _CURVES:
                points = [
                    dict(x=t, y=series[name][k], point_id=f"lag-{k}")
                    for k, t in enumerate(series["lag_ps"])
                    if series["occupied_origins"][k]
                ]
                if points:
                    datasets[name].append(
                        dict(
                            dataset_id=f"condition-{i}-run-{j}",
                            label=row["label"] + (f" (seed {seed})" if seed is not None else ""),
                            x_unit="ps",
                            y_unit="1",
                            points=points,
                            style=dict(marker="circle", width_pt=0, marker_size_pt=5),
                            source=dict(
                                engine="md_analysis_interface",
                                source_sha256=row["profile_sha256"],
                                source_ref=dict(file=row["profile_file"], replica=str(j)),
                                data_note="Conditional on occupied origins with observed endpoints; no interpolation.",
                            ),
                        )
                    )
    files = [("hydrogen.csv", table.getvalue().encode())]
    if has_lags:
        files.append(("hydrogen-lags.csv", lags.getvalue().encode()))
    triple = "-".join(map(str, rows[0]["triple"]))
    for name, label in _CURVES.items():
        if datasets[name]:
            plot = lag_plot(
                name, f"D-H-A {triple}: {label}", datasets[name], None, y_label=label, y_unit="1"
            )
            files.extend(
                [
                    (f"{name}.plot.json", plot.model_dump_json().encode()),
                    (f"{name}.png", render_plot(plot, dpi=160)),
                ]
            )
    return files
