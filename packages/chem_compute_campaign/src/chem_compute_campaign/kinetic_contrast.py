"""Finite barrier changes on an otherwise identical recorded isothermal network."""

from collections import Counter
from typing import TYPE_CHECKING, Any

from .bridge_snapshot import same_input
from .kinetic_sweep import SweepPlot, _page_plot

if TYPE_CHECKING:
    from .kinetic_sweep_report import RecordedSweep

Row = dict[str, Any]


def _network(record: Row) -> tuple[Row, dict[str, float]]:
    item = dict(record["item"])
    item.pop("task_id")
    data = dict(item.pop("handoff"))
    data.pop("page", None)
    grid = data.pop("condition_sweep", {})
    if grid.get("temperatures") or data.get("potential_response"):
        # These tables overwrite the reference step barriers; comparing
        # reference values would not describe the model actually solved.
        raise ValueError("barrier_variant_requires_explicit_isothermal_step_barriers")
    steps = [dict(s) for s in data["steps"]]
    data["steps"] = steps
    barriers = {s["ts"]: s.pop("forward_barrier_ev") for s in steps if "forward_barrier_ev" in s}
    return dict(item=item, handoff=data, parents=record["parents"]), barriers


def _condition(row: Row) -> tuple[Any, ...]:
    # Match on native controls, not rounded display values or ordinal position.
    return (
        row["temperature_k"], row.get("native_potential_scale", row.get("potential_scale")),
        row.get("native_potential_v", row["potential_v"]), row["ph"],
        tuple(sorted(row.get("reservoir", {}).get("activities", {}).items())),
    )


def contrast(options: "RecordedSweep", original: Row, other: Row, base: Row, variant: Row) -> Row:
    """Preserve both sides including unmatched, failed and multiply sampled conditions."""
    left, a = _network(original)
    right, b = _network(other)
    changes = {
        ts: dict(baseline=value, variant=b[ts], delta=b[ts] - value)
        for ts, value in a.items() if ts in b and value != b[ts]
    }
    meta: Row = dict(
        scope="finite_barrier_hypothesis", direction="variant_minus_baseline",
        baseline_task_id=original["item"]["task_id"], variant_task_id=other["item"]["task_id"],
        variant_grid_sha256=variant["grid_sha256"],
        variant_source_sha256=variant["condition_context"]["source_sha256"],
        barriers_ev=changes, variant_status=variant["status"],
        variant_source_ranges=variant["source_ranges"],
        variant_missing_ranges=variant["missing_ranges"], variant_excluded_pages=variant["excluded_pages"],
    )
    if not same_input(left, right) or a.keys() != b.keys():
        meta["reason"] = "different_model_or_reference"
    elif not changes:
        meta["reason"] = "no_explicit_barrier_change"
    first, second = base.pop("table"), variant["table"]
    counts = [Counter(map(_condition, side)) for side in (first, second)]
    candidates = {_condition(row): row for row in second}
    used = set()
    table, plot_rows = [], []

    def append(x: Row | None, y: Row | None, reason: str | None) -> None:
        origin = x or y or {}
        row = {k: origin[k] for k in (
            "temperature_k", "ph", "potential_v", "potential_scale", "reservoir", "activity", "activity_species",
            "native_potential_scale", "native_potential_v",
        ) if k in origin}
        row.update(index=x["index"] if x else None, baseline=x, variant=y, value=None)
        if x is None or y is None or x["value"] is None or y["value"] is None or reason:
            row.update(status="unavailable", reason=reason or "unresolved_endpoint")
        else:
            delta = y["value"] - x["value"]
            row.update(status="paired", value=delta)
            plot_rows.append(dict(row, prediction={
                options.metric: {options.species: delta}, "steady_window": None,
            }))
        table.append(row)

    for x in first:
        key = _condition(x)
        y = candidates.get(key)
        reason = meta.get("reason")
        if any(freq[key] > 1 for freq in counts):
            y, reason = None, reason or "repeated_condition"
        elif y is None:
            reason = reason or "no_matching_variant"
        else:
            used.add(y["index"])
        append(x, y, reason)
    for y in second:
        if y["index"] not in used:
            repeated = any(freq[_condition(y)] > 1 for freq in counts)
            append(None, y, meta.get("reason") or ("repeated_condition" if repeated else "no_matching_baseline"))
    n = len(plot_rows)
    complete = n == len(table) and base["status"] == variant["status"] == "ok"
    status = "unavailable" if not n else "ok" if complete else "partial"
    meta["unpaired_reasons"] = dict(Counter(r["reason"] for r in table if "reason" in r))
    if n:
        largest = max(plot_rows, key=lambda r: abs(r["value"]))
        meta["largest_absolute_change"] = dict(
            baseline_index=largest["index"], variant_index=largest["variant"]["index"], delta=largest["value"],
            baseline_value=largest["baseline"]["value"], variant_value=largest["variant"]["value"],
            conditions={k: largest[k] for k in ("temperature_k", "potential_scale", "potential_v", "ph",
                                               "reservoir") if k in largest},
        )
    base.update(status=status, usable_conditions=n, barrier_contrast=meta)
    base.pop("series")
    if options.include_table:
        base["table"] = table
    if options.include_plot:
        plot = SweepPlot.model_validate(options.model_dump(include=set(SweepPlot.model_fields)))
        context = dict(base["condition_context"], barrier_contrast={
            k: meta[k] for k in ("scope", "direction", "baseline_task_id", "variant_task_id",
                                 "variant_grid_sha256", "variant_source_sha256", "barriers_ev")
        })
        rendered = _page_plot(plot, plot_rows, context, base["grid_sha256"], len(table))
        rendered.update(status=status, scope="paired_predictions")
        base["plot"] = rendered
    return base
