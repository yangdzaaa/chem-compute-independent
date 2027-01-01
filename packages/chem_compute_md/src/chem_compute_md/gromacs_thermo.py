"""Combine measured Grace energy records on their original physical clocks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
from chem_compute_core.runtime_support import JsonDict

from .local_output import parse_md_artifacts, project_xvg
from .sampling_diagnostics import MAX_ROWS, sampling_diagnostics
from .shear_xvg import SHEAR_COMPONENTS
from .time_statistics import check_cadence, decimal_time_ps

_UNITS = {
    "Temperature": "K",
    "Pressure": "bar",
    "Volume": "nm^3",
    "Density": "kg/m^3",
    **dict.fromkeys(
        ("Potential", "Kinetic-En.", "Total-Energy", "Conserved-En.", "Enthalpy"), "kJ/mol"
    ),
}


def energy_inputs(name: str, digest: str, edr_digest: str, selection: str) -> JsonDict:
    """Only suggest a column for an unambiguous, supported named selection."""
    file = {"path": name, "expected_sha256": digest, "source_edr_sha256": edr_digest}
    terms = selection.split()
    if len(terms) == len(SHEAR_COMPONENTS) and set(terms) == set(SHEAR_COMPONENTS):
        return dict(property="viscosity", shear_xvg=file)
    args: JsonDict = {"gromacs_energy": [file]}
    if selection in _UNITS:
        args["column"] = selection
    return args


def _axis(labels: dict[str, str], column: str, unit: str) -> str:
    time = re.fullmatch(r"(?i:Time|t)\s*(?:\((fs|ps|ns)\)|\[(fs|ps|ns)\])", labels.get("xaxis", ""))
    if not time:
        raise ValueError("require an explicit GROMACS Time (fs), (ps) or (ns) axis")
    y = labels.get("yaxis", "").replace(r"\S3\N", "^3").replace("³", "^3")
    category = "Energy" if unit == "kJ/mol" else column
    if not re.fullmatch(
        rf"(?:{re.escape(category)}\s*)?(?:\({re.escape(unit)}\)|\[{re.escape(unit)}\]|{re.escape(unit)})",
        y,
    ):
        raise ValueError(
            f"{column} requires a single explicit {unit} axis; export separate unit groups"
        )
    return next(v for v in time.groups() if v)


def summarize(
    resolve: Callable[[str], Path],
    segments: list[JsonDict],
    column: str,
    start_ps: float,
    destination: Path | None,
    *,
    traces: list[JsonDict] | None = None,
) -> JsonDict:
    if column not in _UNITS:
        raise ValueError("unsupported GROMACS energy column")
    unit = _UNITS[column]
    records: list[tuple[float, float, int, int, float]] = []
    evidence = []
    previous = None
    duplicates = 0
    for number, spec in enumerate(segments):
        if "source_edr_sha256" in spec and not spec.get("expected_sha256"):
            raise ValueError("EDR provenance requires the corresponding XVG expected_sha256")
        path = resolve(spec["path"])
        artifact = project_xvg(path, "energy", spec.get("expected_sha256"))
        parsed = parse_md_artifacts(artifact, include_xvg_rows=True).data["files"][0]
        labels = parsed["xvg_labels"]
        time_unit = _axis(labels, column, unit)
        indices = [int(k[1:]) + 1 for k, v in labels.items() if k.startswith("s") and v == column]
        if len(indices) != 1 or indices[0] >= parsed["column_count"]:
            raise ValueError(f"require exactly one measured {column} legend")
        index = indices[0]
        rows = parsed["xvg_rows"]
        if len(rows) + len(records) > MAX_ROWS + 1:
            raise ValueError("at most 250000 distinct GROMACS energy records")
        clock = np.asarray([decimal_time_ps(str(r[0]), time_unit) for r in rows])
        if not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
            raise ValueError("require increasing finite GROMACS observation times")
        shared = False
        if previous is not None:
            if clock[0] < previous[0]:
                raise ValueError("GROMACS time reset or overlapping energy segments")
            if clock[0] == previous[0]:
                if rows[0][index] != previous[1] or len(rows) == 1:
                    raise ValueError("conflicting or wholly repeated GROMACS boundary")
                shared = True
                duplicates += 1
        for i in range(int(shared), len(rows)):
            records.append((clock[i], rows[i][index], number, i, rows[i][0]))
        previous = records[-1]
        evidence.append(
            dict(
                segment=number,
                path=spec["path"],
                source_sha256=parsed["source_sha256"],
                source_edr_sha256=spec.get("source_edr_sha256"),
                time_unit=time_unit,
                legend_index=index - 1,
                row_count=len(rows),
                time_range_ps=[float(clock[0]), float(clock[-1])],
                shared_boundary=shared,
            )
        )
    if not records or len(records) > MAX_ROWS:
        raise ValueError("require 1-250000 distinct GROMACS energy records")
    data = np.asarray(records)
    times = data[:, 0]
    first = int(np.searchsorted(times, start_ps))
    if first == len(records):
        raise ValueError("start time excludes all GROMACS samples")
    selected = data[first:, :2]
    values = selected[:, 1]
    uniform = len(values) > 1
    try:
        check_cadence(selected[:, 0], {})
    except ValueError:
        uniform = False
    digest = hashlib.sha256(
        json.dumps([column, unit, evidence, first], sort_keys=True).encode()
    ).hexdigest()
    result: JsonDict = dict(
        status="ok",
        column=column,
        unit=unit,
        manifest_sha256=digest,
        gromacs_energy=evidence,
        duplicates_removed=duplicates,
        discarded_rows=first,
        requested_start_ps=start_ps,
        row_count=len(values),
        time_range_ps=[float(times[first]), float(times[-1])],
        uniform_time=uniform,
        mean=float(values.mean()),
        min=float(values.min()),
        max=float(values.max()),
        last=float(values[-1]),
        sampling_diagnostics=sampling_diagnostics(
            selected,
            sample_count=len(values),
            source_sha256=digest,
            metadata=dict(xaxis="Time (ps)", yaxis=unit),
            legends={0: column},
        )
        if uniform
        else dict(status="unavailable", reason="no_uniform_time_interval"),
        scientific_qualification_passed=False,
        scope="One declared trajectory. Equal observed row weights, no interpolation. A matching boundary and clock do not prove checkpoint continuity, stationarity, or equilibration. Units from Grace headers. EDR identities, if supplied, are provenance only; only XVGs are read locally.",
    )
    if destination is not None or traces is not None:
        trace = dict(
            time_ps=times,
            segment=data[:, 2].astype(int),
            source_row=data[:, 3].astype(int),
            native_time=data[:, 4],
            selected=np.arange(len(records)) >= first,
        )
        trace[column] = data[:, 1]
        if traces is not None:
            traces.append(trace)
        if destination is not None:
            from .openmm_thermo_report import publish

            result["report"] = publish(destination, result, [trace])
    return result


def compare_seeds(
    resolve: Callable[[str], Path],
    entries: list[JsonDict],
    column: str,
    start_ps: float,
    destination: Path | None,
) -> JsonDict:
    """A collection is NOT a concatenated energy series or an independent sample."""
    seeds = [row["seed"] for row in entries]
    if not 1 <= len(entries) <= 8 or len(set(seeds)) != len(seeds):
        raise ValueError("require one to eight distinct GROMACS seed entries")
    runs: list[JsonDict] = []
    skipped = []
    traces: list[JsonDict] = []
    for entry in entries:
        seed = entry["seed"]
        option = entry.get("thermo_inputs", {}).get(column)
        if entry["status"] != "ok" or entry["missing_terms"] or not option:
            skipped.append(
                dict(
                    seed=seed,
                    reason=entry.get("reason", "unavailable_seed")
                    if entry["status"] != "ok"
                    else "missing_term",
                    missing_terms=entry["missing_terms"],
                )
            )
            continue
        if option["column"] != column:
            raise ValueError("thermo_inputs column and requested quantity disagree")
        row = summarize(
            resolve,
            option["gromacs_energy"],
            column,
            start_ps,
            None,
            traces=traces if destination else None,
        )
        row.update(seed=seed)
        runs.append(row)
    if not runs:
        raise ValueError("no successful seed contains this production observable")
    for row in runs:
        source = row["gromacs_energy"][0]
        row["shared_source_with"] = [
            other["seed"]
            for other in runs
            if other is not row
            and any(
                source[k] == other["gromacs_energy"][0][k]
                for k in ("source_edr_sha256", "source_sha256")
            )
        ]
    result: JsonDict = dict(
        status="ok",
        column=column,
        unit=_UNITS[column],
        requested_start_ps=start_ps,
        gromacs_runs=runs,
        excluded_seeds=skipped,
        complete=not skipped,
        manifest_sha256=hashlib.sha256(
            json.dumps([column, start_ps, entries], sort_keys=True).encode()
        ).hexdigest(),
        scientific_qualification_passed=False,
        scope="Each seed uses its own production window and diagnostics. Excluded seeds contribute no observations. No averaging or independent-replica inference. A shared source marks matching EDR or XVG hashes, not necessarily overlapping observations.",
    )
    if destination is not None:
        from .openmm_thermo_report import publish

        result["report"] = publish(destination, result, traces)
    return result


def collected_inputs(
    replicas: list[JsonDict],
    collected: dict[str, str],
    outputs: dict[int, int | None],
    bound: dict[tuple[int, str], list[str]],
    *,
    verified: bool,
    exclusions: list[JsonDict],
) -> tuple[list[JsonDict], bool]:
    """Use the same per-seed production receipt for engine and project collections."""
    results = []
    changed = False
    unavailable = {entry["seed"]: entry["reason"] for entry in exclusions}
    for replica in replicas:
        if not (thermo := replica.get("thermo_plan")):
            continue
        seed = replica["seed"]
        exports = thermo["exports"]
        absent = [term for term, name in exports.items() if name not in collected]
        row: JsonDict = dict(seed=seed, status="unavailable", missing_terms=absent)
        if (
            verified
            and outputs.get(seed) == 0
            and all(
                name in collected and bound.get((seed, name)) == [collected[name]]
                for name in replica["production_artifacts"]
            )
        ):
            if collected[thermo["source_mdp"]] != thermo["source_mdp_sha256"]:
                changed = True
            elif seed in unavailable:
                row["reason"] = unavailable[seed]
            else:
                row.update(
                    status="ok",
                    thermo_inputs={
                        term: energy_inputs(
                            name, collected[name], collected[thermo["source_edr"]], term
                        )
                        for term, name in exports.items()
                    },
                )
        results.append(row)
    return results, changed
