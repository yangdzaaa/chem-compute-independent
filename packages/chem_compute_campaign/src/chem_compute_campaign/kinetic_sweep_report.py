"""Read-only projection of completed condition pages from a single immutable snapshot."""

import json
from collections import Counter
from hashlib import sha256
from typing import Any, Literal

from chem_compute_core.electrochemistry import nernst_ev_per_ph
from pydantic import Field

from .kinetic_handoff import Name
from .kinetic_sweep import SweepPlot, _page_plot, _series_labels


class RecordedSweep(SweepPlot):
    page_ids: list[Name] = Field(default_factory=list)
    task_prefix: Name | None = None
    potential_scale: Literal["SHE", "RHE"] | None = None
    include_table: bool = False
    include_plot: bool = False

    def select(self, anchor: str, task_ids: list[str]) -> set[str]:
        if self.task_prefix:
            if self.page_ids or not anchor.startswith(self.task_prefix):
                raise ValueError("choose_page_ids_or_common_sweep_task_prefix")
            return {key for key in task_ids if key.startswith(self.task_prefix)}
        if not set(self.page_ids) <= set(task_ids):
            raise ValueError("snapshot_inspection_requires_known_task")
        return {anchor, *self.page_ids}


def _page(record: dict[str, Any]) -> dict[str, Any] | None:
    result = record.get("result", {})
    outputs = result.get("required_followups")
    if (
        result.get("status") != "ok" or not isinstance(outputs, list) or not outputs
        or not isinstance(outputs[0], dict) or outputs[0].get("type") != "open_condition_sweep"
    ):
        return None
    page: dict[str, Any] = outputs[0]
    return page


def _identity(page: dict[str, Any], record: dict[str, Any]) -> str:
    # The solver grid alone cannot identify a bound adsorption receipt or its parents.
    payload = [
        page["grid_sha256"], page["total_conditions"], page["normalization"],
        page.get("condition_context"), page.get("periodic_state"), record["parents"],
    ]
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _observation(raw: dict[str, Any], options: RecordedSweep) -> dict[str, Any]:
    # Summary and full solver responses have different extra fields. Compare
    # the requested observation, never entire network or solver diagnostics.
    raw = options.project(raw)
    row = {k: v for k, v in raw.items() if k != "prediction"}
    native = row["potential_scale"]
    if options.potential_scale and native != options.potential_scale:
        if native not in ("SHE", "RHE") or row["ph"] is None or row["potential_v"] is None:
            raise ValueError("sweep_scale_conversion_requires_SHE_or_RHE_and_ph")
        sign = 1 if native == "SHE" else -1
        row.update(
            native_potential_scale=native, native_potential_v=row["potential_v"],
            potential_scale=options.potential_scale,
            potential_v=row["potential_v"] + sign * nernst_ev_per_ph(row["temperature_k"]) * row["ph"],
        )
    prediction = raw.get("prediction", {})
    value = prediction.get(options.metric, {}).get(options.species)
    if value is None or row[options.axis] is None:
        row.setdefault("reason", "axis_or_species_unavailable")
    else:
        row["prediction"] = {
            options.metric: {options.species: value}, "steady_window": prediction["steady_window"],
        }
    return row


def _gaps(indices: list[int], total: int) -> list[list[int]]:
    """Inclusive ranges without expanding a potentially billion-point grid."""
    missing = []
    start = 0
    for index in indices:
        if index > start:
            missing.append([start, index - 1])
        start = index + 1
    if start < total:
        missing.append([start, total - 1])
    return missing


def recorded_sweep(
    options: RecordedSweep, anchor: str, keys: set[str], records: dict[str, Any],
) -> dict[str, Any]:
    base = _page(records[anchor])
    if not base or not base.get("condition_context"):
        raise ValueError("recorded_condition_sweep_with_reference_context_required")
    identity = _identity(base, records[anchor])
    context = dict(base["condition_context"], source_sha256=identity)
    if options.metric == "net_product_selectivity" and not context.get("review_products"):
        handoff = records[anchor].get("item", {}).get("handoff", {})
        context["review_products"] = (handoff.get("steady_review") or {}).get("products")
    options = options.resolved(context)
    if options.potential_scale:
        context["potential_scale"] = options.potential_scale
    total = base["total_conditions"]
    rows: dict[int, dict[str, Any]] = {}
    duplicates: set[int] = set()
    conflicts: set[int] = set()
    excluded = {}
    sources = {}
    for key in sorted(keys):
        record = records.get(key, {})
        page = _page(record)
        if not page:
            excluded[key] = "not_a_completed_sweep" if record else "shard_unavailable"
            continue
        if _identity(page, record) != identity:
            excluded[key] = "different_grid_or_reference"
            continue
        sources[key] = [page["offset"], page["offset"] + page["attempted_conditions"] - 1]
        for raw in page["conditions"]:
            index = raw["index"]
            row = _observation(raw, options)
            if index in rows:
                if row == rows[index]:
                    duplicates.add(index)
                else:
                    conflicts.add(index)
            else:
                rows[index] = row

    missing = _gaps(sorted(rows), total)
    for index in conflicts:
        rows[index] = dict(index=index, status="conflict", reason="conflicting_observations",
                           temperature_k=None, potential_v=None, ph=None)
    ordered = [rows[i] for i in sorted(rows)]
    failed = [r["index"] for r in ordered if r["status"] == "failed"]
    groups: dict[tuple[str, ...], list[tuple[float, int]]] = {}
    table = []
    for row in ordered:
        pred = row.get("prediction", {})
        value = pred.get(options.metric, {}).get(options.species)
        if value is not None:
            labels = _series_labels(row, options.axis, context.get("potential_scale"))
            groups.setdefault(labels, []).append((value, row["index"]))
        if options.include_table:
            table.append(dict(
                **{k: v for k, v in row.items() if k != "prediction"},
                value=value, steady_window=pred.get("steady_window"),
            ))

    def endpoint(point: tuple[float, int]) -> dict[str, Any]:
        y, i = point
        return dict(index=i, axis_value=rows[i][options.axis], value=y,
                    steady_window=rows[i]["prediction"]["steady_window"])

    series = []
    for labels, points in groups.items():
        low, high = min(points), max(points)
        series.append(dict(
            fixed_conditions=list(labels), count=len(points),
            minimum=endpoint(low), maximum=endpoint(high),
        ))
        if options.metric == "net_product_selectivity":
            splits = [rows[i]["split"] for _, i in points]
            series[-1].update(
                leading_product_counts=dict(Counter(s["leader"] for s in splits if s["leader"])),
                ties=sum(s["lead_status"] == "tie" for s in splits),
                unresolved_leads=sum(s["leader"] is None and s["lead_status"] != "tie" for s in splits),
                sampled_endpoints_support_count=sum(s["sampled_endpoints_support"] for s in splits),
            )
    count = sum(len(points) for points in groups.values())
    status = "unavailable" if not count else "partial" if count < total or excluded else "ok"
    plot = SweepPlot(axis=options.axis, metric=options.metric, species=options.species,
                     products=options.products, electron_equivalents=options.electron_equivalents)
    result = dict(
        **{**plot.model_dump(exclude_none=True), **plot.split_basis()},
        status=status, grid_sha256=base["grid_sha256"],
        condition_context=context, total_conditions=total, usable_conditions=count,
        scientific_qualification="not_evaluated", value_unit=plot.value_axis()[1],
        axis_unit={"potential_v": "V", "temperature_k": "K", "ph": None}[options.axis],
        series=series, source_ranges=sources, excluded_pages=excluded, missing_ranges=missing,
        failed_indices=failed, conflict_indices=sorted(conflicts), duplicate_indices=sorted(duplicates - conflicts),
    )
    if options.metric == "net_product_selectivity":
        result["omitted_reasons"] = dict(Counter(r["reason"] for r in ordered if "reason" in r))
    if options.include_table:
        result["table"] = table
    if options.include_plot:
        rendered = _page_plot(plot, ordered, context, base["grid_sha256"], total)
        rendered.update(status=status, scope="recorded_grid", missing_ranges=missing)
        result["plot"] = rendered
    return result
