"""Expand one project measurement sheet into the existing, hash-bound observation model."""

import csv
import io
from collections.abc import Callable
from typing import Any, Literal

from pydantic import Field

from .kinetic_handoff import Input, Name
from .kinetics_inference_inputs import DataSource, Observable, Observation, ObservationConversion

Row = dict[str, Any]
Reader = Callable[[str], Row]
Column = Literal["id", "condition_id", "channel", "end_s", "start_s", "value", "sigma", "repeats", "unit"]


class Channel(Input):
    observable: Observable
    noise_model: Literal["gaussian", "log_gaussian"]
    mode: Literal["instantaneous", "window_mean"]
    conversion: ObservationConversion | None = None


class ObservationTable(Input):
    """Optional handoff.observation_table instead of document.conditions[].observations.

    UTF-8 CSV: id, condition_id, channel, end_s, value, sigma; optional unit and repeats.
    For window_mean add start_s. Sigma is in reported units or natural-log space per
    channel. Each condition keeps its declared source and CSV order for correlations.
    """

    path: Name = Field(pattern=r"\.[cC][sS][vV]$")
    sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    channels: dict[Name, Channel] = Field(min_length=1)
    columns: dict[Column, Name] = Field(default_factory=dict, description="Logical field to actual CSV header.")


def _parse(table: ObservationTable, sheet: Row, conditions: list[Row]) -> list[Row]:
    if table.sha256 and sheet["hash"] != table.sha256:
        raise ValueError("observation_table_sha256_mismatch")
    if any("observations" in c for c in conditions):
        raise ValueError("choose_inline_observations_or_project_table")
    by_id: dict[str, list[Row]] = {c["id"]: [] for c in conditions}
    for declared in conditions:
        DataSource.model_validate(declared["source"])
    reader = csv.reader(io.StringIO(sheet["content"].removeprefix("\ufeff"), newline=""), strict=True)
    headers = [key.strip() for key in next(reader, [])]
    if not all(headers) or len(set(headers)) != len(headers):
        raise ValueError("expected_distinct_csv_headers")
    required = {"id", "condition_id", "channel", "end_s", "value", "sigma"} | table.columns.keys()
    if any(c.mode == "window_mean" for c in table.channels.values()):
        required.add("start_s")
    mapping = {str(k): v for k, v in table.columns.items()}
    columns = {k: mapping.get(k, k) for k in required | {"unit", "start_s", "repeats"}}
    if len(set(columns.values())) != len(columns):
        raise ValueError("measurement_column_mapping_collision")
    missing = sorted(k for k in required if columns[k] not in headers)
    if missing:
        raise ValueError(f"measurement_columns_missing:{missing}")
    for ordinal, values in enumerate(reader, 1):
        if len(values) != len(headers):
            raise ValueError(f"measurement_csv_row_width:{ordinal}")
        cells = dict(zip(headers, values, strict=True))
        row = {k: cells[v].strip() for k, v in columns.items() if v in cells}
        condition, name = row["condition_id"], row["channel"]
        if condition not in by_id or name not in table.channels:
            raise ValueError(f"unknown_measurement_condition_or_channel:{ordinal}")
        channel = table.channels[name]
        unit = channel.conversion.unit if channel.conversion else channel.observable.unit
        if "unit" in row and row["unit"] != unit:
            raise ValueError(f"measurement_unit_mismatch:{ordinal}")
        records = by_id[condition]
        if len(records) >= 256:
            raise ValueError("too_many_observations_for_fit_condition")
        try:
            time = dict(mode=channel.mode, end_s=float(row["end_s"]))
            if row.get("start_s"):
                time["start_s"] = float(row["start_s"])
            noise = dict(model=channel.noise_model, sigma=float(row["sigma"]))
            if "repeats" in row:
                noise["repeats"] = int(row["repeats"])
            observation = Observation.model_validate(dict(
                id=row["id"], value=float(row["value"]), time=time, observable=channel.observable,
                conversion=channel.conversion, noise=noise,
                csv_record=dict(path=table.path, sha256=sheet["hash"], record=ordinal, channel=name,
                                columns=table.columns),
            ))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"invalid_measurement_record:{ordinal}") from exc
        records.append(observation.model_dump(mode="json", exclude_none=True))
    if any(not rows for rows in by_id.values()):
        raise ValueError("missing_measurements_for_declared_condition")
    return [dict(c, observations=by_id[c["id"]]) for c in conditions]


def _recorded_channels(conditions: list[Row]) -> Row:
    channels = {}
    for condition in conditions:
        for row in condition.get("observations", []):
            if origin := row.get("csv_record"):
                channels[origin["channel"]] = dict(
                    observable=row["observable"], mode=row["time"]["mode"],
                    noise_model=row["noise"]["model"], conversion=row.get("conversion"),
                )
    return channels


def bind_table(handoff: Row, read: Reader) -> Row:
    values = dict(handoff)
    document = values["document"]
    conditions = document.get("conditions", [])
    copied = "observation_table" not in handoff
    if copied:
        # An inspect(input=true) copy is editable. A source hash identifies
        # bytes, not the values now in this caller's expanded observations.
        channels = _recorded_channels(conditions)
        if not channels:
            return handoff
        receipt = table_receipt(document)
        if not receipt:
            raise ValueError("missing_measurement_sheet_records")
        receipt.pop("records")
        table = ObservationTable.model_validate(dict(receipt, channels=channels))
        conditions = [{k: v for k, v in c.items() if k != "observations"} for c in conditions]
    else:
        table = ObservationTable.model_validate(values.pop("observation_table"))
    try:
        rows = _parse(table, read(table.path), conditions)
    except csv.Error as exc:
        raise ValueError("invalid_measurement_csv") from exc
    if copied and rows != document["conditions"]:
        raise ValueError("measurement_records_do_not_match_csv")
    return dict(values, document=dict(document, conditions=rows))


def table_receipt(document: Row) -> Row | None:
    origins = [row["csv_record"] for c in document["conditions"] for row in c["observations"] if row.get("csv_record")]
    if not origins:
        return None
    first = origins[0]
    if (len(origins) != sum(len(c["observations"]) for c in document["conditions"])
            or any(any(row[k] != first[k] for k in ("path", "sha256", "columns")) for row in origins)
            or sorted(row["record"] for row in origins) != list(range(1, len(origins) + 1))):
        raise ValueError("inconsistent_measurement_sheet_records")
    return dict(path=first["path"], sha256=first["sha256"], records=len(origins), columns=first["columns"])
