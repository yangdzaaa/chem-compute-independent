"""Finite barrier changes on an otherwise identical recorded isothermal network."""

import math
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


def _paired_barriers(original: Row, other: Row, base: Row, variant: Row) -> Row | None:
    """Resolve two materialized networks, a parent/child in either order, or siblings."""
    if any("steady_review" in r["item"]["handoff"] and "barrier_from_task" in r["item"]
           for r in (original, other)):
        return None
    first = base["condition_context"].get("barrier_hypothesis")
    second = variant["condition_context"].get("barrier_hypothesis")
    if not first and not second:
        left, a = _network(original)
        right, b = _network(other)
        if not same_input(left, right) or a.keys() != b.keys():
            return None
    else:
        parent_id = (first or second)["baseline_task_id"]
        grid = (first or second)["baseline_grid_sha256"]
        digest = (first or second)["baseline_digest"]
        reference: dict[str, float] = {}
        for record, report, link in ((original, base, first), (other, variant, second)):
            if not link:
                if record["item"]["task_id"] != parent_id or report["grid_sha256"] != grid:
                    return None
                continue
            if (link["baseline_task_id"] != parent_id or link["baseline_grid_sha256"] != grid
                    or link["baseline_digest"] != digest or record["parents"].get(parent_id) != digest):
                return None
            for ts, values in link["barriers_ev"].items():
                if reference.setdefault(ts, values["baseline"]) != values["baseline"]:
                    return None

        def applied(link: Row | None) -> dict[str, float]:
            values = dict(reference)
            if link:
                values.update({ts: entry["variant"] for ts, entry in link["barriers_ev"].items()})
            return values

        a, b = applied(first), applied(second)
    return {
        ts: dict(baseline=value, variant=b[ts], delta=b[ts] - value)
        for ts, value in a.items() if value != b[ts]
    }


def contrast(options: "RecordedSweep", original: Row, other: Row, base: Row, variant: Row) -> Row:
    """Preserve both sides including unmatched, failed and multiply sampled conditions."""
    changes = _paired_barriers(original, other, base, variant)
    meta: Row = dict(
        scope="finite_barrier_hypothesis", direction="variant_minus_baseline",
        baseline_task_id=original["item"]["task_id"], variant_task_id=other["item"]["task_id"],
        variant_grid_sha256=variant["grid_sha256"],
        variant_source_sha256=variant["condition_context"]["source_sha256"],
        barriers_ev=changes or {}, variant_status=variant["status"],
        variant_source_ranges=variant["source_ranges"],
        variant_missing_ranges=variant["missing_ranges"], variant_excluded_pages=variant["excluded_pages"],
    )
    if linked := variant["condition_context"].get("barrier_hypothesis"):
        meta["hypothesis_ref"] = linked["hypothesis_ref"]
    if changes is None:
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
            k: meta[k] for k in ("scope", "hypothesis_ref", "direction", "baseline_task_id", "variant_task_id",
                                 "variant_grid_sha256", "variant_source_sha256", "barriers_ev") if k in meta
        })
        rendered = _page_plot(
            plot, plot_rows, context, base["grid_sha256"], len(table),
            overlay_products=options.overlay_products, variant_context=variant["condition_context"],
        )
        rendered.update(status=status, scope="paired_predictions")
        base["plot"] = rendered
    return base


def bind_hypothesis(child: Row, source: Row, page: Row) -> tuple[Row, Row]:
    """Keep the parent's network intact. Only a separately gated child is evaluated."""
    link = child["barrier_from_task"]
    task_id = source["task_id"]
    review = child["handoff"].get("steady_review")
    local = review is not None
    keys = {"task_id", "grid_sha256"}
    if not local:
        keys.update({"forward_barriers_ev", "hypothesis_ref"})
    expected = dict(model="open", steady_review=review) if local else dict(model="open")
    if (
        set(link) != keys
        or child.get("task_family") != "microkinetics"
        or child.get("depends_on") != [task_id]
        or task_id not in child.get("_parent_digests", {})
        or child.get("system_ref") != source.get("system_ref")
        or child["handoff"] != expected
        or source.get("task_family") != "microkinetics"
        or page.get("type") != "open_condition_sweep"
        or link["grid_sha256"] != page.get("grid_sha256")
        or (not local and (not isinstance(link["hypothesis_ref"], str) or not link["hypothesis_ref"].strip()))
    ):
        raise ValueError("barrier_hypothesis_requires_matching_recorded_grid_and_source")
    network = source["handoff"]
    # Cursors are grid-specific. Use the actual returned page coordinates,
    # not an input offset of zero on a cursor-selected continuation page.
    selection = dict(offset=page["offset"], limit=page["attempted_conditions"],
                     detail=network.get("page", {}).get("detail", "summary"))
    if local:
        # Unlike a finite hypothesis, the stationary review perturbs the
        # resolved TS at each point, after thermal or potential transforms.
        if ("barrier_from_task" in source or network.get("model") != "open"
                or not network.get("condition_sweep") or not isinstance(review, dict)
                or not review.get("product") or not review.get("step_ev")):
            raise ValueError("local_control_requires_saved_scan_and_explicit_product_and_step_ev")
        return dict(network, page=selection, steady_review=review), dict(
            scope="local_paired_transition_state_shift", baseline_task_id=task_id,
            baseline_grid_sha256=page["grid_sha256"], baseline_digest=child["_parent_digests"][task_id],
        )
    if (
        "barrier_from_task" in source or network.get("model") != "open"
        or (network.get("condition_sweep") or {}).get("temperatures") or "potential_response" in network
    ):
        raise ValueError("barrier_variant_requires_explicit_isothermal_step_barriers")
    values = link["forward_barriers_ev"]
    if not isinstance(values, dict) or not values:
        raise ValueError("explicit_hypothesis_barriers_ev_required")
    steps = [dict(s) for s in network["steps"]]
    changes = {}
    for step in steps:
        ts = step["ts"]
        if ts not in values:
            continue
        if "neb" in step or "forward_barrier_ev" not in step:
            raise ValueError(f"cannot_override_bound_barrier:{ts}")
        before, after = step["forward_barrier_ev"], values[ts]
        if type(after) not in (int, float) or not math.isfinite(after) or after < 0 or after == before:
            raise ValueError(f"changed_finite_nonnegative_barrier_required:{ts}")
        changes[ts] = dict(baseline=before, variant=after, delta=after-before)
        step["forward_barrier_ev"] = after
    if changes.keys() != values.keys():
        raise ValueError("unknown_hypothesis_transition_state")
    return dict(network, steps=steps, page=selection), dict(
        scope="finite_barrier_hypothesis", hypothesis_ref=link["hypothesis_ref"],
        baseline_task_id=task_id, baseline_grid_sha256=page["grid_sha256"],
        baseline_digest=child["_parent_digests"][task_id], barriers_ev=changes,
    )


def _signed_prediction(record: Row) -> tuple[Row, Row]:
    """Use endpoint outputs, not a new integration or a scan page."""
    result = record["result"]
    source = record["item"].get("reference_from_task_id")
    output = result["required_followups"][0] if result["required_followups"] else {}
    periodic = output.get("periodic_state", {})
    if (result["status"] != "ok" or output.get("type") not in {"open_mass_action", "closed_single_site_transient"}
            or not source or source not in record["parents"] or not periodic.get("free_energy")):
        raise ValueError("prediction_pair_requires_completed_models_linked_to_signed_minima")
    conditions = dict(
        reference_task_id=source, reference_digest=record["parents"][source],
        system_ref=periodic["system_ref"], time_s=output["time_s"],
        initial_nonzero={k: v for k, v in output["initial"].items() if v != 0},
    )
    if output["type"] == "closed_single_site_transient":
        conditions.update(
            temperature_k=output["temperature_k"], method_profile=output["method_profile"],
            reference_state=output["reference"]["reference_state"], unit=periodic["free_energy"]["unit"],
            site=output["reference"]["site"], normalization="conserved_single_site_population",
        )
    else:
        che = output.get("che", {})
        rate = output["rates"][0]
        conditions.update(
            method_profile=rate["method_profile"], temperature_k=rate["temperature_k"],
            reference_state=rate["reference_state"], unit=rate["unit"],
            potential_v=che.get("potential_v"), potential_scale=che.get("convention", {}).get("potential_scale"),
            ph=che.get("ph"), normalization=output["normalization"], pools=output["pools"],
            reservoir_activities=output["reservoir_activities"],
        )
    return output, conditions


def _recorded_sample(output: Row, task_id: str, time_s: float) -> Row:
    if time_s == output["time_s"]:
        return output
    row = next((p for p in output.get("history", []) if p["time_s"] == time_s), None)
    if row is None:
        raise ValueError(f"time_not_recorded:{task_id}")
    if output["type"] == "open_mass_action":
        # Open histories store reservoir production, not the instantaneous
        # rate table (which can itself be coverage-dependent).
        return dict(
            time_s=time_s, coverage=row["coverage"], species=output["species"],
            residual_s_inv=row.get("residual_s_inv"), residual_within_tolerance=row.get("residual_within_tolerance"),
            reservoir_production_per_site_s=row.get("production_per_site_s", {}),
            yield_per_site=row.get("yield_per_site", {}),
            rates=[dict(
                ts=r["ts"], reactants=r["reactants"], products=r["products"],
                connectivity_evidence=r.get("connectivity_evidence"), flux_status="not_recorded_at_sample",
            ) for r in output["rates"]],
        )
    # A fixed barrier's Eyring constants are unchanged. Its flux is not:
    # never reuse a terminal flux or residual at an earlier sampled time.
    rates = []
    for step in output["rates"]:
        updated = {k: v for k, v in step.items() if not k.endswith("flux_per_site_s")}
        fluxes = row.get("net_flux_per_site_s", {})
        if step["ts"] in fluxes:
            updated["net_flux_per_site_s"] = fluxes[step["ts"]]
        rates.append(updated)
    return dict(time_s=time_s, rates=rates, coverage=row["coverage"], residual_s_inv=row.get("residual_s_inv"))


def recorded_pair(
    anchor: str, other: str, records: dict[str, Row], surface: list[str], channels: list[str],
    time_s: float | None = None, reservoirs: list[str] | None = None,
) -> Row:
    """Matched endpoint amounts only. Never subtract fluxes of differently bound steps."""
    if anchor == other or not (surface or channels or reservoirs):
        raise ValueError("select_two_predictions_and_surface_or_channels")
    first, base = _signed_prediction(records[anchor])
    second, candidate = _signed_prediction(records[other])
    if first["type"] != second["type"]:
        raise ValueError("cannot_compare_closed_populations_to_open_amounts")
    closed = first["type"] == "closed_single_site_transient"
    if closed and reservoirs:
        raise ValueError("closed_models_have_no_reservoir_exchange")
    if time_s is not None:
        first = _recorded_sample(first, anchor, time_s)
        second = _recorded_sample(second, other, time_s)
        base["time_s"] = candidate["time_s"] = time_s
    mismatches = [k for k in base if not same_input(base[k], candidate[k])]
    shared = first.get("species", {}).keys() & second.get("species", {}).keys()
    if any(not same_input(first["species"][name], second["species"][name]) for name in shared):
        mismatches.append("shared_species_or_standard_state")
    if not same_input(records[anchor]["item"]["handoff"].get("film_boundary"),
                      records[other]["item"]["handoff"].get("film_boundary")):
        mismatches.append("film_boundary")

    def compare(field: str, name: str) -> Row:
        a, b = first.get(field, {}).get(name), second.get(field, {}).get(name)
        return dict(
            baseline=a, candidate=b,
            candidate_minus_baseline=b-a if not mismatches and a is not None and b is not None else None,
        )

    amounts = {name: compare("coverage", name) for name in surface}
    exchange = {
        name: dict(
            net_production_per_site_s=compare("reservoir_production_per_site_s", name),
            net_yield_per_site=compare("yield_per_site", name),
        )
        for name in reservoirs or []
    }
    fields = (
        "flux_status", "reactants", "products", "reactant", "product", "connectivity_evidence", "forward_s_inv", "reverse_s_inv",
        "forward_barrier_ev", "reverse_barrier_ev", "reaction_ev", "instantaneous_forward_s_inv",
        "instantaneous_reverse_s_inv", "instantaneous_forward_barrier_ev", "instantaneous_reverse_barrier_ev",
        "instantaneous_reaction_ev", "forward_flux_per_site_s", "reverse_flux_per_site_s", "net_flux_per_site_s",
    )

    def rates(output: Row, key: str) -> Row:
        links = records[key]["item"].get("neb_from_task_ids", {})
        return {
            r["ts"]: dict(neb_task_id=links.get(r["ts"]), **{k: r[k] for k in fields if k in r})
            for r in output["rates"] if r["ts"] in channels
        }

    left, right = rates(first, anchor), rates(second, other)
    return dict(
        baseline_task_id=anchor, candidate_task_id=other, conditions=base,
        candidate_conditions={k: candidate[k] for k in base if k in mismatches}, mismatches=mismatches,
        status="different_conditions" if mismatches else "matched_conditions",
        steady_window=dict(baseline=first.get("steady_window"), candidate=second.get("steady_window")),
        residual_within_tolerance=dict(baseline=first.get("residual_within_tolerance"),
                                       candidate=second.get("residual_within_tolerance")),
        residual_s_inv=dict(baseline=first.get("residual_s_inv"), candidate=second.get("residual_s_inv")),
        surface=amounts, surface_basis=(
            "fraction_of_closed_single_site_population" if closed else
            "sample_amount_per_reference_site" if time_s is not None else "endpoint_amount_per_reference_site"
        ),
        **(dict(reservoirs=exchange, exchange_basis="signed_net_release_positive_consumption_negative") if exchange else {}),
        channels={name: dict(baseline=left.get(name), candidate=right.get(name)) for name in channels},
        scope=("recorded_model_samples_not_steady_state_rankings" if time_s is not None
               else "recorded_model_endpoints_not_steady_state_rankings"),
        missing_value="not_recorded_in_model",
    )
