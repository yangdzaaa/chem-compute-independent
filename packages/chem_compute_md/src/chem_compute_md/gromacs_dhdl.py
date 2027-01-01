"""Read fixed-state GROMACS dhdl XVG output for alchemical analysis."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from chem_compute_md.time_statistics import decimal_time_ps, within_gap_limit

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_SUBTITLE = re.compile(rf"^T\s*=\s*({_NUMBER})\s*\(K\).*?state\s+(\d+)\s*:\s*([^=]+?)\s*=\s*(.+)$")
_SCALAR_SUBTITLE = re.compile(rf"^T\s*=\s*({_NUMBER})\s*\(K\).*?lambda\s*=\s*({_NUMBER})$")
_LEGEND = re.compile(r'@\s+s(\d+)\s+legend\s+"([^"]+)"')
_FOREIGN = re.compile(r"^(?:\\xD\\f\{\}H\s+\\xl\\f\{\}|Delta H(?: lambda)?)\s+to\s+(.+)$")
_FOREIGN_NATIVE = re.compile(
    r"^(?:\\DeltaH|DeltaH|\\xD\\f\{\}H)\s+"
    r"(?:\\lambda|lambda|\\xl\\f\{\})\s+to\s+(.+)$"
)
# A Grace axis describes the whole table. An explicitly different unit on
# one series cannot safely be repaired by trusting either source alone.
_PER_MOLE_KJ = re.compile(
    r"(?<!\w)kJ\s*(?:/\s*mol|mol\s*(?:\^?-1|⁻¹|\\S-1\\N))(?![\w/])"
)
_CONFLICT = re.compile(
    r"(?<!\w)(?:[kmM]?J|[kK]?cal|[mM]?eV|[mM]?[Hh]artree|Ha|Ry|k_?B\s*T|kT|K)(?!\w)"
)
_MAX_ROWS = 250_000
_MAX_MATRIX_CELLS = 2_000_000


@dataclass(frozen=True)
class DhdlWindow:
    state: int
    components: tuple[str, ...]
    time_ps: NDArray[np.float64]
    differences_kj_mol: dict[int, NDArray[np.float64]]
    derivative_kj_mol: NDArray[np.float64] | None
    source: dict[str, Any]
    component_derivatives: dict[str, NDArray[np.float64]] = field(default_factory=dict)


def _lambda_vector(value: str) -> tuple[float, ...]:
    value = value.strip()
    if value.startswith("(") != value.endswith(")"):
        raise ValueError("unbalanced lambda vector in XVG header")
    fields = value.removeprefix("(").removesuffix(")").split(",")
    if any(re.fullmatch(_NUMBER, field.strip()) is None for field in fields):
        raise ValueError("invalid numeric lambda vector in XVG header")
    vector = tuple(float(field) for field in fields)
    if not all(0 <= entry <= 1 for entry in vector):
        raise ValueError("XVG lambda labels must lie within [0, 1]")
    return vector


def femtoseconds_to_ps(token: str) -> float:
    """Scale decimal XVG time before rounding once to the comparison precision."""
    return decimal_time_ps(token, "fs")


def _read_rows(
    path: Path, *, width_budget: int, time_unit: str
) -> tuple[list[str], NDArray[np.float64], str, tuple[int, int]]:
    metadata: list[str] = []
    rows: list[tuple[float, ...]] = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size > 256 * 1024 * 1024:
            raise ValueError("XVG exceeds the local 256 MiB file limit")
        width = None
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            line = raw.decode("utf-8").strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("@") and not rows:
                metadata.append(line)
                if len(metadata) > 1024:
                    raise ValueError("too many XVG header records")
                continue
            if not raw.endswith(b"\n"):
                raise ValueError(f"incomplete XVG data record at line {line_number}")
            fields = line.split()
            if width is None:
                width = len(fields)
            if len(fields) != width or width < 2:
                raise ValueError(f"inconsistent XVG row width at line {line_number}")
            if len(rows) >= _MAX_ROWS or (len(rows) + 1) * width > width_budget:
                raise ValueError("XVG exceeds the local analysis row or cell limit")
            try:
                if time_unit == "fs":
                    rows.append((femtoseconds_to_ps(fields[0]), *map(float, fields[1:])))
                else:
                    rows.append(tuple(map(float, fields)))
            except ValueError as exc:
                raise ValueError(f"invalid XVG numeric row at line {line_number}") from exc
        after = path.stat()
        attrs = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, attr) != getattr(after, attr) for attr in attrs):
            raise ValueError("XVG changed while it was read. Recollect a closed output and retry.")
    data = np.asarray(rows, dtype=float)
    if len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("XVG requires at least two finite numeric rows")
    return metadata, data, digest.hexdigest(), (before.st_dev, before.st_ino)


def _check_energy_unit(text: str, state: int, field: str) -> None:
    if _CONFLICT.search(_PER_MOLE_KJ.sub("", text)):
        raise ValueError(f"DHDL state_index={state}, {field}: unit conflicts with kJ/mol: {text}")


def _header(
    metadata: list[str],
    states: list[tuple[float, ...]],
    state: int,
    temperature: float,
    time_unit: str,
) -> tuple[tuple[str, ...], dict[int, str]]:
    subtitles = [line.split('"', 2)[1] for line in metadata if re.match(r'@\s+subtitle\s+"', line)]
    parsed = _SUBTITLE.fullmatch(subtitles[0]) if len(subtitles) == 1 else None
    scalar = _SCALAR_SUBTITLE.fullmatch(subtitles[0]) if len(subtitles) == 1 else None
    if parsed is None and scalar is None:
        raise ValueError("expected a fixed-state GROMACS XVG subtitle with temperature and lambda")
    if parsed is not None:
        observed_temperature, observed_state, names, vector = parsed.groups()
        components = tuple(
            part.strip() for part in names.strip().removeprefix("(").removesuffix(")").split(",")
        )
    else:
        assert scalar is not None
        observed_temperature, scalar_lambda = scalar.groups()
        observed_state = state
        components = ("fep-lambda",)
        vector = scalar_lambda
    if (
        len(components) != len(states[state])
        or len(set(components)) != len(components)
        or any(re.fullmatch(r"[a-z][a-z0-9-]*-lambda", name) is None for name in components)
    ):
        raise ValueError("unexpected lambda component names or dimension")
    observed_vector = _lambda_vector(vector) if parsed is not None else (float(vector),)
    if int(observed_state) != state or observed_vector != states[state]:
        raise ValueError("XVG subtitle lambda state differs from the requested state identity")
    if float(observed_temperature) != temperature:
        raise ValueError("XVG subtitle temperature differs from temperature_k")
    if {"mass-lambda", "temperature-lambda"}.intersection(components):
        raise ValueError(
            "mass/temperature lambda schedules require explicit ensemble reduced potentials"
        )
    xaxis = [line for line in metadata if re.match(r"@\s+xaxis\s+label\s+", line)]
    if len(xaxis) != 1 or not re.fullmatch(
        rf'@\s+xaxis\s+label\s+"Time\s*\({time_unit}\)"', xaxis[0], re.I
    ):
        raise ValueError(f"expected the XVG time axis to declare {time_unit}")
    yaxis = [line for line in metadata if re.match(r"@\s+yaxis\s+label\s+", line)]
    if len(yaxis) != 1 or not yaxis[0].endswith('(kJ/mol)"'):
        raise ValueError(
            f"DHDL state_index={state}: expected the XVG energy axis to declare kJ/mol"
        )
    _check_energy_unit(yaxis[0], state, "energy axis")
    labels = {}
    for line in metadata:
        if match := _LEGEND.fullmatch(line):
            column = int(match[1]) + 1
            if column in labels:
                raise ValueError("duplicate XVG series legend")
            _check_energy_unit(match[2], state, f"XVG s{column - 1} (column {column}, time=0)")
            labels[column] = match[2]
    if "Thermodynamic state" in labels.values():
        raise ValueError("expanded-ensemble state changes require a fixed-state export")
    return components, labels


def _suffix_overlap(parts: list[NDArray[np.float64]], data: NDArray[np.float64]) -> int:
    """Match an exact numeric suffix, possibly spanning more than one prior file."""
    if not parts:
        return 0
    overlap = int(np.searchsorted(data[:, 0], parts[-1][-1, 0], side="right"))
    if overlap == len(data):
        raise ValueError("restart has no new XVG samples or clock reset")
    remaining = overlap
    for prior in reversed(parts):
        if not remaining:
            break
        take = min(remaining, len(prior))
        if not np.array_equal(prior[-take:], data[remaining - take : remaining]):
            raise ValueError("conflicting XVG restart overlap in time or energy columns")
        remaining -= take
    if remaining:
        raise ValueError("XVG restart precedes first observation")
    return overlap


def _window_rows(
    window: dict[str, Any], states: list[tuple[float, ...]], temperature: float, width_budget: int
) -> tuple[tuple[str, ...], dict[int, str], NDArray[np.float64], str, dict[str, Any]]:
    following = window.get("continuations", [])
    gap = window.get("max_sample_gap_ps")
    if following and (len(following) > 127 or gap is None or not 0 < gap < np.inf):
        raise ValueError(
            "native DHDL continuations require max_sample_gap_ps and at most 128 files"
        )
    parts: list[NDArray[np.float64]] = []
    records: list[dict[str, Any]] = []
    cells = joined = 0
    layout = None
    for item in [window, *following]:
        path = Path(item["path"])
        unit = item.get("time_unit", window.get("time_unit", "ps"))
        if unit not in ("ps", "fs"):
            raise ValueError("native XVG time must declare ps or fs")
        try:
            metadata, data, digest, identity = _read_rows(
                path, width_budget=width_budget - cells, time_unit=unit
            )
            cells += data.size
            if item.get("expected_sha256", digest) != digest:
                raise ValueError("XVG SHA-256 differs from the collected artifact identity")
            components, labels = _header(metadata, states, window["state_index"], temperature, unit)
            if labels.keys() != set(range(1, data.shape[1])):
                raise ValueError("XVG series legends must account for every numeric data column")
            if parts and (components, labels) != layout:
                raise ValueError("XVG restart component order or legends changed")
            layout = components, labels
            if np.any(np.diff(data[:, 0]) <= 0):
                raise ValueError(
                    "XVG timestamps repeat or roll back. Recover a continuous restart export."
                )
            overlap = _suffix_overlap(parts, data)
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        source = dict(path=str(path), sha256=digest, file_identity=identity, time_unit=unit)
        if not following:
            return components, labels, data, unit, dict(**source, cells_read=cells)
        parts.append(data[overlap:])
        records.append(
            dict(
                **source,
                time_range_ps=data[[0, -1], 0].tolist(),
                overlap_rows_removed=overlap,
                first_xvg_row=overlap,
                last_xvg_row=len(data) - 1,
                first_joined_row=joined,
                last_joined_row=joined + len(data) - overlap - 1,
            )
        )
        joined += len(data) - overlap
        if joined > _MAX_ROWS:
            raise ValueError("joined XVG exceeds the local analysis row limit")
    merged = np.concatenate(parts, axis=0)
    if gap is None or not within_gap_limit(merged[:, 0], gap):
        raise ValueError("joined XVG exceeds max_sample_gap_ps before cropping")
    return (
        components,
        labels,
        merged,
        unit,
        dict(
            segments=records,
            cells_read=cells,
            joined_rows=joined,
            overlap_rows_removed=sum(row["overlap_rows_removed"] for row in records),
            row_basis="Zero-based numeric rows after exact overlap removal; segments map joined rows to native XVG rows.",
            checkpoint_chain_verified=False,
        ),
    )


def _vector_columns(
    components: tuple[str, ...],
    labels: dict[int, str],
    derivatives: set[int],
    states: list[tuple[float, ...]],
    state: int,
) -> dict[str, int]:
    """Bind each changing coordinate to its own explicitly named derivative."""
    selected = {}
    for i, name in enumerate(components):
        if all(row[i] == states[0][i] for row in states):
            continue
        matches = []
        for index in derivatives:
            legend, equals, value = labels[index].partition("=")
            names = re.findall(r"\b[a-z][a-z0-9-]*-lambda\b", legend)
            if name not in names:
                continue
            if len(names) != 1 or (
                equals and _lambda_vector(value) not in ((states[state][i],), states[state])
            ):
                raise ValueError(f"ambiguous or mismatched derivative legend for {name}")
            matches.append(index)
        if len(matches) != 1:
            raise ValueError(f"vector TI requires one named derivative for {name} in state {state}")
        selected[name] = matches[0]
    return selected


def read_dhdl_window(
    window: dict[str, Any],
    states: list[tuple[float, ...]],
    temperature: float,
    *,
    width_budget: int = _MAX_MATRIX_CELLS,
    vector_ti: bool = False,
) -> DhdlWindow:
    path = Path(window["path"])
    state = window["state_index"]
    if type(state) is not int or not 0 <= state < len(states):
        raise ValueError("state_index must refer to gromacs_lambda_states in native state order")
    if "time_column" in window:
        raise ValueError("native XVG time is the first column and must declare ps or fs")
    try:
        components, labels, data, unit, source = _window_rows(
            window, states, temperature, width_budget
        )
        if "production" in window or "production_binding_sha256" in window:
            from .gromacs_dhdl_handoff import binding

            if (
                not {"production", "expected_sha256", "production_binding_sha256"} <= window.keys()
                or "continuations" in window
                or binding(window, states, components) != window["production_binding_sha256"]
            ):
                raise ValueError("DHDL production binding differs from XVG, schedule or components")
            source["production"] = window["production"]
            source["production_binding_sha256"] = window["production_binding_sha256"]
        times = data[:, 0]
        # GROMACS 2022 writes time to four decimal places.
        time_rounding = 0.00005 * (0.001 if unit == "fs" else 1)
        if "expected_last_time_ps" in window:
            # A nominal print precision must never match a neighbouring sample.
            error = abs(times[-1] - window["expected_last_time_ps"])
            if not (
                error <= time_rounding + 4 * np.spacing(abs(times[-1]))
                and error < (times[-1] - times[-2]) / 2
            ):
                raise ValueError("XVG last time differs from expected_last_time_ps")
        source["recorded_time_range_ps"] = times[[0, -1]].tolist()
        for key in ("expected_last_time_ps", "max_sample_gap_ps"):
            if key in window:
                source[key] = window[key]
        timespan = window.get("time_range_ps", times[[0, -1]])
        start, stop = timespan
        if not times[0] <= start < stop <= times[-1]:
            raise ValueError("time_range_ps must lie within the recorded XVG")
        # Retain bracketing rows for TI interpolation and exact raw rows for BAR/MBAR.
        left = np.searchsorted(times, start, side="right") - 1
        right = np.searchsorted(times, stop, side="left") + 1
        data, times = data[left:right], times[left:right]
        origin_rows = np.flatnonzero((times >= start) & (times <= stop))
        if len(origin_rows) < 2:
            raise ValueError("time_range_ps needs at least two recorded XVG samples")
        maximum_gap = window.get("max_sample_gap_ps")
        if maximum_gap is not None and not within_gap_limit(times, maximum_gap):
            raise ValueError("selected XVG range exceeds max_sample_gap_ps")
        diffs = {}
        for energy_column, label in labels.items():
            if match := (_FOREIGN_NATIVE.fullmatch(label) or _FOREIGN.fullmatch(label)):
                target = _lambda_vector(match[1])
                if target not in states:
                    raise ValueError("unexpected foreign-state lambda vector in XVG legend")
                index = states.index(target)
                if index in diffs:
                    raise ValueError("duplicate foreign-state lambda vector in XVG legends")
                diffs[index] = data[:, energy_column]
        if state in diffs and np.any(diffs[state] != 0):
            raise ValueError("the sampled state's Delta H column must be zero")
        diffs[state] = np.zeros(len(times))
        derivatives = {column for column, label in labels.items() if "dh/d" in label.lower()}
        column = window.get("dudlambda_column")
        gradient = {}
        if vector_ti:
            if column is not None:
                raise ValueError("vector TI uses named components, not dudlambda_column")
            columns = _vector_columns(components, labels, derivatives, states, state)
            gradient = {name: data[:, index] for name, index in columns.items()}
            source["derivative_columns"] = columns
        if column is not None and column not in derivatives:
            raise ValueError("dudlambda_column must identify a derivative legend in native XVG")
        if not vector_ti and column is None and len(derivatives) == 1:
            column = next(iter(derivatives))
        if column is not None and len(components) == 1:
            name, equals, value = labels[column].partition("=")
            component = re.search(r"\b[a-z][a-z0-9-]*-lambda\b", name)
            if (component and component[0] != components[0]) or (
                equals and _lambda_vector(value) != states[state]
            ):
                # A mismatched derivative cannot be used for TI or for thinning.
                # Foreign Delta H columns remain usable for BAR and MBAR.
                if "dudlambda_column" in window:
                    raise ValueError("requested derivative legend differs from XVG subtitle")
                column = None
        return DhdlWindow(
            state,
            components,
            times,
            diffs,
            None if column is None else data[:, column],
            dict(
                **source,
                replica_id=window.get("replica_id"),
                state_index=state,
                time_range_ps=[float(start), float(stop)],
                sample_count=len(origin_rows),
                observed_time_range_ps=times[origin_rows[[0, -1]]].tolist(),
                first_xvg_row=int(left + origin_rows[0]),
                last_xvg_row=int(left + origin_rows[-1]),
                lambda_vector=list(states[state]),
                derivative_column=column,
                foreign_state_indices=sorted(diffs),
                shared_energy_columns=[
                    label
                    for label in labels.values()
                    if label.startswith(("Potential Energy ", "Total Energy ", "pV "))
                ],
            ),
            component_derivatives=gradient,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"GROMACS dhdl {path}: {exc}") from exc
