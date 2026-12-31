"""Select a D-H-A triple or combine same-pair counts within a run on its native lag grid."""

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


def select_pair(summary: Record, runs: list[Record], pair: list[int]) -> Record:
    """Pool occupied D-H-A origins, never logical-OR masks or replica histories."""
    if len(pair) != 2 or len(set(pair)) != 2 or any(type(i) is not int or i < 0 for i in pair):
        raise ValueError("require distinct zero-based D,H")
    for row, run in zip(summary["runs"], runs, strict=True):
        if row["hydrogen_network"]["geometry"] != runs[0]["hydrogen_network"]["geometry"]:
            raise ValueError("different hydrogen geometry criteria within a replica group")
        bonds = [b for b in run["hydrogen_residence"] if b["triple"][:2] == pair]
        acceptors = [b["triple"][2] for b in bonds]
        if (
            not bonds
            or len(set(acceptors)) != len(bonds)
            or any(type(a) is not int or a < 0 or a in pair for a in acceptors)
            or any(len(b["triple"]) != 3 for b in bonds)
        ):
            raise ValueError("require distinct measured acceptors for the selected D-H pair")
        if any("lag_correlations" not in b for b in bonds):
            raise ValueError("D-H original-pair analysis requires archived lag correlations")
        grid = bonds[0]["lag_correlations"]["lag_ps"]
        origins = [0] * len(grid)
        counts = {name: [0] * len(grid) for name in _CURVES}
        for bond in bonds:
            _validate(run, bond)
            lags = bond["lag_correlations"]
            if lags["lag_ps"] != grid:
                raise ValueError("different acceptor lag grids within run")
            for i, n in enumerate(lags["occupied_origins"]):
                origins[i] += n
                if n:
                    for name in _CURVES:
                        counts[name][i] += round(n * lags[name][i])
        pooled = dict(lag_ps=grid, occupied_origins=origins, numerator=counts)
        for name, values in counts.items():
            pooled[name] = [v / n if n else None for v, n in zip(values, origins, strict=True)]
        row["same_acceptor"] = pooled
        row["measured_acceptors"] = sorted(acceptors)
    return dict(summary, donor_hydrogen=pair, detail="hydrogen")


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
        row["hydrogen_residence"] = bond.copy()
        if row["hydrogen_network"]["geometry"] != runs[0]["hydrogen_network"]["geometry"]:
            raise ValueError("different hydrogen geometry criteria within a replica group")
        selected.append(dict(detail="hydrogen", hydrogen_residence=matches))
    return dict(summary, detail="hydrogen", triple=triple, hydrogen_dynamics=combine(selected))


def replay_horizon(summary: Record, runs: list[Record], horizon: float) -> None:
    """Re-evaluate an observed-entry horizon, never using lag origins as spells."""
    from .time_statistics import survival_from_follow_up

    for row, run in zip(summary["runs"], runs, strict=True):
        bond = row["hydrogen_residence"]
        original = next(b for b in run["hydrogen_residence"] if b["triple"] == bond["triple"])
        key = ",".join(map(str, bond["triple"]))
        data = run.get("hydrogen_entry_follow_up", {}).get(key)
        if not data:
            raise ValueError("hydrogen profile lacks entry follow-up; reread the trajectory")
        times, counts, censored = data["exit_ps"], data["counts"], data["censored_ps"]
        span = run["observed_duration_ps"]
        if (
            len(times) != len(counts)
            or len(censored) > 1
            or any(type(n) is not int or not 1 <= n <= run["frames"] for n in counts)
            or sum(counts) + len(censored) > run["frames"]
            or any(not 0 < t <= span for t in times)
            or any(not 0 <= t <= span for t in censored)
        ):
            raise ValueError("inconsistent hydrogen entry follow-up")
        prior = original["residence_survival"]
        replay = survival_from_follow_up(times, censored, counts)
        for key in (
            "entry_events",
            "exits_observed",
            "known_entry_right_censored",
            "horizon_ps",
            "restricted_mean_ps",
            "survival_at_horizon",
        ):
            value = replay[key]
            if not (
                math.isclose(value, prior[key], rel_tol=1e-12)
                if type(value) is float
                else value == prior[key]
            ):
                raise ValueError("inconsistent hydrogen entry follow-up")
        bond["residence_at_horizon"] = survival_from_follow_up(
            times, censored, counts, horizon_ps=horizon
        )
        # Refresh the selected archived triple, not the source receipt or any
        # unselected triple whose reported horizon has not been recomputed.
        run["hydrogen_residence"] = [
            bond if item is original else item for item in run["hydrogen_residence"]
        ]
    summary["residence_horizon_ps"] = horizon


def hydrogen_files(rows: list[Record], pair_runs: list[list[Record]]) -> list[tuple[str, bytes]]:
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
    follow_up = (
        (
            "requested_horizon_ps",
            "observed_follow_up_limit_ps",
            "entry_events",
            "exits_observed",
            "known_entry_right_censored",
            "restricted_mean_ps",
            "survival_at_horizon",
            "status",
        )
        if any("residence_horizon_ps" in row for row in rows)
        else ()
    )
    summary.writerow([*keys, "observed_duration_ps", *fields, "lower_ps", "upper_ps", *follow_up])
    if pair_runs:
        curves.writerow(
            [
                *keys[:4],
                "lag_ps",
                "occupied_origins",
                "continuous_count",
                "intermittent_count",
                *_CURVES,
            ]
        )
    else:
        curves.writerow([*keys, "lag_ps", "occupied_origins", *_CURVES])
    datasets: dict[str, list[Record]] = {k: [] for k in _CURVES}
    has_lags = False
    for i, row in enumerate(rows):
        for j, run in enumerate(row["runs"]):
            seed = run.get("seed")
            identity = [row["label"], seed]
            if pair_runs:
                bonds = [
                    b
                    for b in pair_runs[i][j]["hydrogen_residence"]
                    if b["triple"][:2] == row["donor_hydrogen"]
                ]
                series = run["same_acceptor"]
                curve_id = [*identity, *row["donor_hydrogen"]]
            else:
                bonds = [run["hydrogen_residence"]]
                series = bonds[0].get("lag_correlations")
                curve_id = [*identity, *row["triple"]]
            for bond in bonds:
                bounds = bond["mean_complete_residence_bounds_ps"] or [None, None]
                summary.writerow(
                    [
                        *identity,
                        *bond["triple"],
                        run["observed_duration_ps"],
                        *(bond[k] for k in fields),
                        *bounds,
                        *(bond["residence_at_horizon"].get(k) for k in follow_up),
                    ]
                )
            if not series:
                continue
            has_lags = True
            for k, t in enumerate(series["lag_ps"]):
                curves.writerow(
                    [
                        *curve_id,
                        t,
                        series["occupied_origins"][k],
                        *(series["numerator"][name][k] for name in _CURVES if pair_runs),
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
                                data_note="Pooled occupied D-H-A origins retaining the original acceptor, not a union or exchange rate."
                                if pair_runs
                                else "Conditional on occupied origins with observed endpoints; no interpolation.",
                            ),
                        )
                    )
    files = [("hydrogen.csv", table.getvalue().encode())]
    if has_lags:
        files.append(
            (
                "hydrogen-same-acceptor-lags.csv" if pair_runs else "hydrogen-lags.csv",
                lags.getvalue().encode(),
            )
        )
    selection = "-".join(map(str, rows[0]["donor_hydrogen" if pair_runs else "triple"]))
    for name, label in _CURVES.items():
        if datasets[name]:
            title = (
                f"D-H {selection}: same acceptor, pooled D-H-A origins"
                if pair_runs
                else f"D-H-A {selection}: {label}"
            )
            axis = f"{label} (same A, pooled D-H-A origins)" if pair_runs else label
            name_out = "same_acceptor_" + name if pair_runs else name
            plot = lag_plot(name_out, title, datasets[name], None, y_label=axis, y_unit="1")
            files.extend(
                [
                    (f"{name_out}.plot.json", plot.model_dump_json().encode()),
                    (f"{name_out}.png", render_plot(plot, dpi=160)),
                ]
            )
    return files
