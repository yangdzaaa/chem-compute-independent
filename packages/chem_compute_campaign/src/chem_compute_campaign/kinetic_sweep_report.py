"""Read-only projection of completed condition pages from a single immutable snapshot."""

import json
import math
from collections import Counter
from hashlib import sha256
from typing import Annotated, Any, Literal

from chem_compute_core.electrochemistry import nernst_ev_per_ph
from pydantic import Field
from scipy.constants import Boltzmann, elementary_charge

from .kinetic_handoff import Input, Name
from .kinetic_site_pool import project_pool, selected_pool, site_pools
from .kinetic_sweep import CONTROL_METRICS, SweepPlot, _page_plot, _series_labels, recorded_controls


class ProductComparison(Input):
    from_index: int = Field(ge=0)
    to_index: int = Field(ge=0)
    barrier_errors: Literal["shared_additive_offsets"] | None = None


class BarrierVariant(Input):
    """Separate model in this snapshot with different explicit standard barriers only."""

    task_id: Name
    page_ids: list[Name] = Field(default_factory=list)


class RecordedSweep(SweepPlot):
    """bridge_batch snapshot_page.inspect.kinetic_sweep on a saved snapshot.

    Select the anchor alone, additional page_ids or a common task_prefix. Controls
    require a recorded transition_state for the selected product. Only net product
    selectivity accepts compare and a product list or electron equivalents; omitting
    both product fields retains the reviewed product set. No solver is run.
    """

    local_order_indices: list[Annotated[int, Field(ge=0)]] | None = Field(
        default=None, min_length=3, max_length=3,
        description="Three recorded indices in increasing activity order for a local net production slope.",
    )
    local_activation_indices: list[Annotated[int, Field(ge=0)]] | None = Field(
        default=None, min_length=3, max_length=3,
        description="Three recorded indices in increasing K for apparent activation energy from net production. "
                    "Optional transition_state also reads the input reference barriers, not a control assignment.",
    )
    compare: ProductComparison | None = None
    barrier_variant: BarrierVariant | None = None
    page_ids: list[Name] = Field(default_factory=list)
    task_prefix: Name | None = None
    candidate_pages: dict[Name, list[Name]] | None = Field(
        default=None, min_length=1,
        description="Additional independent candidate task IDs mapped to their continuation page IDs. "
                    "Returns a compact matrix of recorded endpoints, not a ranking or pooled grid.",
    )
    potential_scale: Literal["SHE", "RHE"] | None = None
    overlay_products: bool = Field(
        default=False, description="Show every listed net product share as a separate series and numeric CSV column.",
    )
    include_table: bool = False
    include_plot: bool = False

    def select(self, anchor: str, task_ids: list[str]) -> set[str]:
        if self.candidate_pages:
            if (self.task_prefix or self.include_plot or self.overlay_products or self.barrier_variant
                    or self.local_order_indices or self.local_activation_indices or self.compare
                    or self.metric in CONTROL_METRICS or self.site_pool):
                raise ValueError("candidate_pages_requires_explicit_pages_and_one_endpoint_metric")
            selected = [anchor, *self.page_ids, *self.candidate_pages]
            for pages in self.candidate_pages.values():
                selected.extend(pages)
            if len(selected) != len(set(selected)) or not set(selected) <= set(task_ids):
                raise ValueError("candidate_pages_require_disjoint_known_tasks")
            return set(selected)
        if self.overlay_products and self.metric != "net_product_selectivity":
            raise ValueError("overlay_products_requires_net_product_selectivity")
        if self.local_activation_indices and (
            self.axis != "temperature_k" or self.metric != "reservoir_production_per_site_s" or self.barrier_variant
        ):
            raise ValueError("local_activation_requires_temperature_and_net_reservoir_production")
        if self.local_order_indices and (
            self.axis != "activity" or self.metric != "reservoir_production_per_site_s" or self.barrier_variant
        ):
            raise ValueError("local_order_requires_activity_and_net_reservoir_production")
        if self.barrier_variant:
            if self.compare:
                raise ValueError("choose_endpoint_or_barrier_comparison")
            original = self.model_copy(update={"barrier_variant": None}).select(anchor, task_ids)
            other = {self.barrier_variant.task_id, *self.barrier_variant.page_ids}
            if not other <= set(task_ids) or original & other:
                raise ValueError("choose_two_disjoint_sets_of_recorded_pages")
            return original | other
        if self.compare and self.metric != "net_product_selectivity":
            raise ValueError("product_comparison_requires_net_product_selectivity")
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


def _review_products(context: dict[str, Any], record: dict[str, Any]) -> list[str] | None:
    # Older pages stored the product basis only on the owning handoff.
    handoff = record.get("item", {}).get("handoff", {})
    names: list[str] | None = context.get("review_products") or (handoff.get("steady_review") or {}).get("products")
    return names


def _pools(page: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    # Earlier pages predate the compact post-binding site inventory.
    if "site_pools" in page:
        return dict(page["site_pools"])
    return site_pools(record.get("item", {}).get("handoff", {}))


def recorded_options(page: dict[str, Any], record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Only inspect the anchor page. A grid declaration is not a saved observation."""
    context = page.get("condition_context")
    if not context:
        return {"status": "missing_reference_context"}
    rows = [row for row in page["conditions"] if row.get("status") == "evaluated" and row.get("prediction")]
    axes = {}
    for axis, unit in (("potential_v", "V"), ("ph", None), ("temperature_k", "K")):
        values = {row[axis] for row in rows if row.get(axis) is not None}
        if values:
            axes[axis] = dict(unit=unit, distinct_values=len(values), minimum=min(values), maximum=max(values))
    controls: dict[str, set[float]] = {}
    for row in rows:
        for name, value in row.get("reservoir", {}).get("activities", {}).items():
            controls.setdefault(name, set()).add(value)
    if controls:
        axes["activity"] = dict(
            unit="dimensionless", species_count=len(controls),
            controls=[dict(activity_species=name, distinct_values=len(controls[name]),
                           minimum=min(controls[name]), maximum=max(controls[name]))
                      for name in sorted(controls)[:12]],
        )
    metrics = {}
    for metric in ("coverage", "reservoir_production_per_site_s", "reservoir_formation_per_site_s"):
        names = sorted({
            name for row in rows for name, value in row["prediction"].get(metric, {}).items()
            if value is not None
        })
        if names and axes:
            option = SweepPlot.model_validate(dict(metric=metric, species=names[0], axis=next(iter(axes))))
            label, unit = option.value_axis()
            metrics[metric] = dict(label=label, unit=unit, species=names[:12], species_count=len(names))
    if "coverage" in metrics:
        available = {
            name: sorted(data["site_weights"])[:12] for name, data in _pools(page, record or {}).items()
            if any(data["site_weights"].keys() <= row["prediction"].get("coverage", {}).keys() for row in rows)
        }
        if available:
            names = sorted(available)[:12]
            metrics["site_fraction"] = dict(unit="fraction", site_pools=names, pool_count=len(available),
                                             species_by_pool={k: available[k] for k in names})
    products = _review_products(context, record or {})
    if axes and products and len(products) >= 2 and len(products) == len(set(products)):
        option = SweepPlot.model_validate(dict(
            metric="net_product_selectivity", species=products[0], products=products, axis=next(iter(axes)),
        ))
        for row in rows:
            review = row["prediction"].get("steady_review", {})
            if set(products) != (review.get("selectivity") or {}).keys():
                continue
            split = option.project(row).get("split", {})
            if split.get("fractions") and split.get("sampled_endpoints_support"):
                label, unit = option.value_axis()
                metrics[option.metric] = dict(
                    label=label, unit=unit, species=products[:12], species_count=len(products),
                    basis=option.split_basis()["basis"], product_source="steady_review.products",
                    overlay_products_available=True,
                )
                break
    for metric in CONTROL_METRICS:
        pairs = sorted({
            (species, ts) for row in rows
            for species, controls in recorded_controls(row["prediction"].get("steady_review", {}), metric).items()
            for ts, value in controls.items() if value is not None
        })
        if axes and pairs:
            metrics[metric] = dict(
                unit="dimensionless", pair_count=len(pairs),
                pairs=[dict(species=name, transition_state=ts) for name, ts in pairs[:12]],
            )
    return dict(
        scope="recorded_page", status="available" if metrics else "no_recorded_values",
        **({"barrier_hypothesis": page["barrier_hypothesis"]} if "barrier_hypothesis" in page else {}),
        offset=page["offset"], attempted_conditions=page["attempted_conditions"],
        total_conditions=page["total_conditions"], evaluated_conditions=len(rows),
        axes=axes, potential_scale=context.get("potential_scale"), metrics=metrics,
    )


def _identity(page: dict[str, Any], record: dict[str, Any]) -> str:
    # The solver grid alone cannot identify a bound adsorption receipt or its parents.
    context = page.get("condition_context")
    parents = record["parents"]
    source = (context or {}).get("control_source")
    if context and source and source.get("baseline_source_sha256") and parents == {
        source["baseline_task_id"]: source["baseline_digest"]
    }:
        # Each review page has its own direct parent, but pages of one
        # signed scan share its complete physical and upstream identity.
        # Keep the exact page provenance on each exported row below.
        context = {k: v for k, v in context.items() if k != "control_source"}
        parents = dict(
            baseline_source_sha256=source["baseline_source_sha256"],
            system_ref=record["item"].get("system_ref"),
        )
    payload = [
        page["grid_sha256"], page["total_conditions"], page["normalization"],
        context, page.get("periodic_state"), parents,
    ]
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _scale_shift(source: str, temperature_k: float, ph: float) -> float:
    """Convert SHE to RHE or vice versa using the sample's own temperature."""
    sign = 1 if source == "SHE" else -1
    shift: float = nernst_ev_per_ph(temperature_k) * ph
    return sign * shift


def _observation(raw: dict[str, Any], options: RecordedSweep) -> dict[str, Any]:
    # Summary and full solver responses have different extra fields. Compare
    # the requested observation, never entire network or solver diagnostics.
    raw = options.project(raw)
    row = {k: v for k, v in raw.items() if k != "prediction"}
    native = row["potential_scale"]
    if options.potential_scale and native != options.potential_scale:
        if native not in ("SHE", "RHE") or row["ph"] is None or row["potential_v"] is None:
            raise ValueError("sweep_scale_conversion_requires_SHE_or_RHE_and_ph")
        row.update(
            native_potential_scale=native, native_potential_v=row["potential_v"],
            potential_scale=options.potential_scale,
            potential_v=row["potential_v"] + _scale_shift(native, row["temperature_k"], row["ph"]),
        )
    prediction = raw.get("prediction", {})
    if raw["index"] in (options.local_order_indices or options.local_activation_indices or []):
        row["flux_resolution_per_site_s"] = prediction.get("flux_resolution_per_site_s", {}).get(options.species)
        row["review_status"] = prediction.get("steady_review", {}).get("status")
    pair = options.compare
    if pair and pair.barrier_errors and raw["index"] in {pair.from_index, pair.to_index}:
        review = prediction.get("steady_review", {})
        row["_sensitivity"] = (
            review.get("barrier_order"), review.get("selectivity_gradient_per_ev", {}).get(options.species),
        )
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


def neb_trace(
    token: str, page: dict[str, Any], baseline: str, owner: dict[str, Any] | None,
) -> dict[str, Any]:
    """Locate each reviewed report by its recorded binding, never by title, energy or TS position."""
    trace: dict[str, Any] = dict(since_token=token, network_task_id=baseline, channels={})
    network = _page(owner or {})
    if not owner or not network or network.get("neb_reference") != page["neb_reference"]:
        return dict(trace, reason="network_record_unavailable")
    item = owner["item"]
    links = item.get("neb_from_task_ids", {})
    inline = {step["ts"]: i for i, step in enumerate(item["handoff"].get("steps", []))
              if (step.get("neb") or {}).get("report")}
    for ts, evidence in page["neb_reference"]["channels"].items():
        channel = {k: evidence[k] for k in (
            "qualification_id", "network_forward_source_direction", "source_endpoint_species",
        )}
        if ts in links and links[ts] in owner["parents"]:
            source = links[ts]
            channel.update(source="neb_qualification", parent_digest=owner["parents"][source])
        elif ts in inline:
            source = baseline
            channel.update(source="inline", step_index=inline[ts])
        else:
            continue
        channel["snapshot_page"] = dict(inspect=dict(task_id=source, input=True))
        trace["channels"][ts] = channel
    return trace


def _reference_barrier(
    ts: str, row: dict[str, Any], handoff: dict[str, Any],
) -> dict[str, Any]:
    """Read the chosen input pair, before any CHE, coverage or activity effects."""
    channel = row.get("neb_barriers_ev", {}).get(ts)
    if channel is not None:
        return dict(source="neb_barriers_ev", thermal_grid_index=channel["thermal_grid_index"],
                    forward_ev=channel["forward"], reverse_ev=channel["reverse"])
    cases = handoff.get("condition_sweep", {}).get("temperatures", [])
    for i, case in enumerate(cases):
        if case["temperature_k"] != row.get("temperature_k"):
            continue
        from .kinetic_sweep import TemperatureCase

        entry = TemperatureCase.model_validate(case)
        if entry.evidence != row.get("temperature_evidence"):
            return dict(reason="temperature_evidence_mismatch")
        step = next((s for s in handoff.get("steps", []) if s["ts"].strip() == ts), None)
        if step is None or ts not in entry.forward_barriers_ev:
            return dict(reason="transition_state_not_recorded_at_temperature")
        left, right = ({k.strip(): v for k, v in step[side].items()} for side in ("reactants", "products"))
        delta = math.fsum(
            (right.get(s, 0) - left.get(s, 0)) * entry.species_g_ev[s] for s in left.keys() | right.keys()
        )
        forward = entry.forward_barriers_ev[ts]
        return dict(source="condition_sweep.temperatures", thermal_grid_index=i,
                    forward_ev=forward, reaction_ev=delta, reverse_ev=forward - delta)
    return dict(reason="temperature_input_not_recorded")


def recorded_sweep(
    options: RecordedSweep, anchor: str, keys: set[str], records: dict[str, Any],
    *, neb_trace: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if options.candidate_pages:
        return _candidate_table(options, anchor, records)
    if options.barrier_variant:
        from .kinetic_contrast import contrast

        other = options.barrier_variant
        other_keys = {other.task_id, *other.page_ids}
        if other.task_id not in records:
            raise ValueError("barrier_variant_shard_unavailable")
        view = options.model_copy(update={"barrier_variant": None, "include_table": True, "include_plot": False})
        baseline = recorded_sweep(view, anchor, keys - other_keys, records)
        variant = recorded_sweep(view, other.task_id, other_keys, records)
        return contrast(options, records[anchor], records[other.task_id], baseline, variant)
    base = _page(records[anchor])
    if not base or not base.get("condition_context"):
        raise ValueError("recorded_condition_sweep_with_reference_context_required")
    identity = _identity(base, records[anchor])
    context = dict(base["condition_context"], source_sha256=identity)
    if options.metric == "net_product_selectivity" and not context.get("review_products"):
        context["review_products"] = _review_products(context, records[anchor])
    reference_ts = options.transition_state if options.local_activation_indices else None
    if reference_ts:
        # The ordinate still describes the net rate, not a TS-control metric.
        options = options.model_copy(update={"transition_state": None})
    options = options.resolved(context)
    if options.site_pool:
        context.update(selected_pool(_pools(base, records[anchor]), options.site_pool, options.species))
    if options.potential_scale:
        context["potential_scale"] = options.potential_scale
    total = base["total_conditions"]
    rows: dict[int, dict[str, Any]] = {}
    duplicates: set[int] = set()
    conflicts: set[int] = set()
    excluded = {}
    sources = {}
    parent_pages: dict[int, dict[str, Any]] = {}
    for key in sorted(keys):
        record = records.get(key, {})
        page = _page(record)
        if not page:
            excluded[key] = "not_a_completed_sweep" if record else "shard_unavailable"
            continue
        if _identity(page, record) != identity:
            excluded[key] = "different_grid_or_reference"
            continue
        if options.site_pool and _pools(page, record).get(options.site_pool) != {
            k: context[k] for k in ("pool_capacity", "site_weights")
        }:
            excluded[key] = "different_or_missing_site_pool"
            continue
        sources[key] = [page["offset"], page["offset"] + page["attempted_conditions"] - 1]
        for raw in page["conditions"]:
            index = raw["index"]
            if options.site_pool:
                raw = project_pool(raw, context, options.species)
            row = _observation(raw, options)
            if index in rows:
                if row == rows[index]:
                    duplicates.add(index)
                else:
                    conflicts.add(index)
            else:
                rows[index] = row
                if "control_source" in page:
                    parent_pages[index] = page["control_source"]

    if parent_pages and len(sources) > 1:
        context.pop("control_source", None)
        for index, source in parent_pages.items():
            rows[index]["control_source"] = source

    missing = _gaps(sorted(rows), total)
    for index in conflicts:
        rows[index] = dict(index=index, status="conflict", reason="conflicting_observations",
                           temperature_k=None, potential_v=None, ph=None)
    if options.compare:
        comparison = _compare(options.compare, options, rows, records[anchor], context.get("potential_scale"))
        for index in (options.compare.from_index, options.compare.to_index):
            rows.get(index, {}).pop("_sensitivity", None)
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
    plot = SweepPlot(axis=options.axis, metric=options.metric, species=options.species, site_pool=options.site_pool,
                     activity_species=options.activity_species, transition_state=options.transition_state,
                     products=options.products, electron_equivalents=options.electron_equivalents)
    result = dict(
        **{**plot.model_dump(exclude_none=True), **plot.split_basis()},
        status=status, grid_sha256=base["grid_sha256"],
        condition_context=context, total_conditions=total, usable_conditions=count,
        scientific_qualification="not_evaluated", value_unit=plot.value_axis()[1],
        axis_unit={"potential_v": "V", "temperature_k": "K", "ph": None, "activity": "dimensionless"}[options.axis],
        series=series, source_ranges=sources, excluded_pages=excluded, missing_ranges=missing,
        failed_indices=failed, conflict_indices=sorted(conflicts), duplicate_indices=sorted(duplicates - conflicts),
    )
    if options.overlay_products:
        result["overlay_products"] = True
    if "neb_reference" in base:
        result["neb_reference"] = base["neb_reference"]
        if neb_trace:
            result["neb_trace"] = neb_trace
    if options.metric in CONTROL_METRICS:
        result["definition"] = "-k_B T d ln(target) / d G_TS; fixed state energies"
        result["target"] = ("net molar share of reviewed products"
                            if options.metric == "degree_of_selectivity_control" else "net product rate")
    if (options.site_pool or options.axis == "activity"
            or options.metric == "net_product_selectivity" or options.metric in CONTROL_METRICS):
        result["omitted_reasons"] = dict(Counter(r["reason"] for r in ordered if "reason" in r))
    if options.compare:
        result["comparison"] = comparison
    if options.local_order_indices or options.local_activation_indices:
        key = "local_order" if options.local_order_indices else "local_activation_ev"
        response = _local_response(options, rows)
        if reference_ts:
            response.update(reference_ts=reference_ts, barrier_basis="network_input_before_potential_and_coverage")
            record = records[anchor]
            if binding := base.get("control_source"):
                # Joined review pages share one input grid, not necessarily the
                # same offset or baseline task ID. Read that grid only once.
                parent = binding["baseline_task_id"]
                owner = records.get(parent, {})
                network = _page(owner)
                if (network and record["parents"] == {parent: binding["baseline_digest"]}
                        and network["grid_sha256"] == binding["baseline_grid_sha256"]
                        and _identity(network, owner) == binding.get("baseline_source_sha256")):
                    record = owner
                    response["reference_task_id"] = parent
            handoff = record.get("item", {}).get("handoff", {})
            for point in response["points"]:
                if point["status"] == "evaluated":
                    point["reference_barrier"] = _reference_barrier(reference_ts, rows[point["index"]], handoff)
        result[key] = response
    if options.include_table:
        result["table"] = table
    if options.include_plot:
        rendered = _page_plot(plot, ordered, context, base["grid_sha256"], total,
                              overlay_products=options.overlay_products,
                              analysis={k: result[k] for k in ("comparison", "neb_trace") if k in result})
        rendered.update(status=status, scope="recorded_grid", missing_ranges=missing)
        result["plot"] = rendered
    return result


def _local_response(options: RecordedSweep, rows: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Quadratic derivative at the middle sample in ln(activity) or 1/T."""
    thermal = bool(options.local_activation_indices)
    points: list[dict[str, Any]] = []
    for index in options.local_order_indices or options.local_activation_indices or []:
        row = rows.get(index, {})
        pred = row.get("prediction", {})
        points.append(dict(
            **{k: row[k] for k in (
                "temperature_evidence", "control_source", "reason", "native_potential_scale", "native_potential_v",
            ) if k in row},
            index=index, status=row.get("status", "missing"), activity=row.get("activity"),
            reservoir=row.get("reservoir"), temperature_k=row.get("temperature_k"),
            potential_v=row.get("potential_v"), potential_scale=row.get("potential_scale"), ph=row.get("ph"),
            flux_resolution_per_site_s=row.get("flux_resolution_per_site_s"),
            steady_window=pred.get("steady_window"), review_status=row.get("review_status"),
            value=pred.get(options.metric, {}).get(options.species),
        ))
    out: dict[str, Any] = dict(
        points=points, status="unavailable", definition="d ln(net production) / d ln(activity)",
        scope="three_recorded_points_at_middle_activity",
    )
    if thermal:
        out.update(definition="-k_B d ln(net production) / d(1/T)", unit="eV",
                   scope="three_recorded_points_at_middle_temperature")
    if any(p["status"] == "missing" for p in points):
        return dict(out, reason="condition_not_recorded")
    if any(p["value"] is None or p[options.axis] is None for p in points):
        return dict(out, reason="rate_or_temperature_unavailable" if thermal else "rate_or_activity_unavailable")
    if thermal and not all(p.get("temperature_evidence") for p in points):
        return dict(out, reason="temperature_evidence_unavailable")
    fixed = {
        (None if thermal else p["temperature_k"], p["potential_scale"], p["ph"],
         tuple(sorted((key, value) for key, value in (p["reservoir"] or {}).get("activities", {}).items()
                      if key != options.activity_species))) for p in points
    }
    if len(fixed) != 1:
        return dict(out, reason="other_conditions_differ")
    if len({p["potential_v"] for p in points}) != 1:
        # A single setpoint converted to a temperature-dependent scale and
        # back can differ in its last bits. Do not merge nearby setpoints by
        # tolerance: require exact replay of each stored native voltage.
        if not thermal or not all("native_potential_v" in p for p in points):
            return dict(out, reason="other_conditions_differ")
        offsets = [_scale_shift(p["potential_scale"], p["temperature_k"], p["ph"]) for p in points]
        for i in (1, 0, 2):
            voltage = points[i]["potential_v"]
            if all(voltage + shift == p["native_potential_v"] for p, shift in zip(points, offsets, strict=True)):
                out["round_trip_potential_v"] = voltage
                break
        else:
            return dict(out, reason="other_conditions_differ")
    a, b, c = [p[options.axis] for p in points]
    if not 0 < a < b < c:
        axis = "temperatures" if thermal else "activities"
        return dict(out, reason=f"positive_increasing_{axis}_required")
    if any(p["steady_window"] != "within_tolerance" or p["review_status"] not in {
        None, "consistent_sampled_endpoints"
    } for p in points):
        return dict(out, reason="stationary_samples_not_supported")
    if any(p["flux_resolution_per_site_s"] is None or
           p["value"] <= p["flux_resolution_per_site_s"] for p in points):
        return dict(out, reason="net_production_not_resolved_positive")

    def delta(x: float, y: float) -> float:
        # log1p preserves closely spaced positive samples, while subtracting
        # logarithms avoids ratio overflow for widely separated ones.
        if abs(y - x) < min(x, y):
            return math.log1p((y - x) / x)
        return math.log(y) - math.log(x)

    x, y, z = [p["value"] for p in points]
    if thermal:
        # Positive spacings in -1/T; preserve the sign of both log-rate changes.
        low, high = (b - a) / b / a, (c - b) / c / b
        if not 0 < low < math.inf or not 0 < high < math.inf:
            return dict(out, reason="reciprocal_temperature_spacing_unresolved")
        kb = Boltzmann / elementary_charge
        left, right = kb * delta(x, y) / low, kb * delta(y, z) / high
        if not (math.isfinite(left) and math.isfinite(right)):
            return dict(out, reason="activation_energy_unresolved")
        return dict(out, status="ok", left_ev=left, right_ev=right,
                    value=left * (high / (low + high)) + right * (low / (low + high)))
    low, high = delta(a, b), delta(b, c)
    left, right = delta(x, y) / low, delta(y, z) / high
    return dict(out, status="ok", left_slope=left, right_slope=right,
                value=(high * left + low * right) / (low + high))


def _compare(
    pair: ProductComparison, options: RecordedSweep, rows: dict[int, dict[str, Any]],
    anchor: dict[str, Any], scale: str | None,
) -> dict[str, Any]:
    """Contrast two observed fractions in one series, never interpolating over missing endpoints."""
    a = rows.get(pair.from_index, {})
    b = rows.get(pair.to_index, {})
    out = pair.model_dump(exclude_none=True)
    out.update(axis=options.axis, species=options.species, direction="to_minus_from",
               axis_unit={"temperature_k": "K", "ph": None, "activity": "dimensionless", "potential_v": "V"}[options.axis])
    for side, row in (("from", a), ("to", b)):
        if row:
            out[side + "_condition"] = {key: row[key] for key in (
                "temperature_k", "potential_v", "potential_scale", "ph", "reservoir",
                "activity", "activity_species", "native_potential_v", "native_potential_scale",
            ) if key in row}
    if "prediction" not in a or "prediction" not in b:
        return dict(out, status="unavailable", reason="missing_or_unresolved_endpoint")
    fixed = _series_labels(a, options.axis, scale)
    if fixed != _series_labels(b, options.axis, scale):
        return dict(out, status="unavailable", reason="different_fixed_conditions")
    left, right = (r["split"]["fractions"][options.species] for r in (a, b))
    out.update(
        status="evaluated", fixed_conditions=list(fixed),
        from_axis_value=a[options.axis], to_axis_value=b[options.axis],
        from_fraction=left, to_fraction=right, delta_fraction=right - left,
        delta_percentage_points=100 * (right - left),
        sampled_endpoints_support=all(r["split"]["sampled_endpoints_support"] for r in (a, b)),
    )
    if pair.barrier_errors is None:
        return dict(out, uncertainty_status="not_requested")
    if options.electron_equivalents:
        return dict(out, uncertainty_status="requires_original_molar_basis")
    if not out["sampled_endpoints_support"]:
        return dict(out, uncertainty_status="requires_matched_sampled_endpoints")
    review = anchor["item"]["handoff"].get("steady_review") or {}
    covariance = review.get("barrier_covariance_ev2")
    if covariance is None:
        return dict(out, uncertainty_status="barrier_covariance_not_recorded")
    order, first = a["_sensitivity"]
    other, second = b["_sensitivity"]
    if not order or order != other or first is None or second is None:
        return dict(out, uncertainty_status="matched_gradients_not_recorded")

    import numpy as np

    # One shared error vector perturbs both endpoints; do not add two
    # marginal variances as if these barrier parameters were independent.
    difference = np.asarray(second) - np.asarray(first)
    variance = float(difference @ np.asarray(covariance) @ difference)
    sigma = max(0.0, variance) ** 0.5
    return dict(
        out, uncertainty_status="first_order_fixed_state_energies",
        sigma_fraction=sigma, sigma_percentage_points=100 * sigma, barrier_order=order,
    )


def _candidate_table(
    options: RecordedSweep, anchor: str, records: dict[str, Any],
) -> dict[str, Any]:
    """Factor repeated controls out of independent task reports; never pool model evidence."""
    fields = ["index", "status", "value", "steady_window", "reason"]
    split_fields = []
    if options.metric == "net_product_selectivity":
        split_fields = ["leader", "lead_status", "sampled_endpoints_support",
                        "denominator_per_site_s", "denominator_resolution_per_site_s"]
    candidates: dict[str, dict[str, Any]] = {}
    contexts: list[dict[str, Any]] = []
    conditions: list[dict[str, Any]] = []
    lookup: dict[str, int] = {}
    context_lookup: dict[str, int] = {}
    view = options.model_copy(update={"candidate_pages": None, "include_table": True})
    for key, pages in {anchor: options.page_ids, **(options.candidate_pages or {})}.items():
        record = records.get(key, {})
        page = _page(record)
        if not page:
            candidates[key] = dict(
                status="unavailable", reason="not_a_completed_sweep" if record else "shard_unavailable",
                caveats=record.get("result", {}).get("caveats", []),
            )
            continue
        try:
            report = recorded_sweep(view, key, {key, *pages}, records)
        except ValueError as exc:
            candidates[key] = dict(status="unavailable", reason=str(exc))
            continue
        task = record["item"]
        network = task["handoff"]
        context = dict(report["condition_context"], normalization=page["normalization"])
        digest = context.pop("source_sha256")
        context.update({k: report[k] for k in (
            "basis", "products", "electron_equivalents", "denominator_unit", "value_unit", "axis_unit",
        ) if k in report})
        # A shared voltage and pH does not imply the same gas feed or site basis.
        if "species" in network:
            context.update({k: network[k] for k in ("initial", "pools", "film_boundary") if k in network})
            context["reservoirs"] = {
                name: {k: state[k] for k in ("formula", "charge", "activity", "pressure_bar",
                                             "standard_pressure_bar", "ideal_solution", "g_ev") if k in state}
                for name, state in network["species"].items() if not state["sites"]
            }
        else:
            context["unresolved_input_task"] = key
        if options.metric == "coverage":
            target = network.get("species", {}).get(options.species)
            if target is None:
                receipt = (page.get("periodic_state") or {}).get("free_energy", {})
                target = next((r for r in receipt.get("rows", []) if r["state_id"] == options.species), {})
            context["surface_species"] = {
                k: target[k] for k in ("formula", "net_formula", "charge", "sites") if k in target
            }
        signature = json.dumps(context, sort_keys=True, allow_nan=False)
        if signature not in context_lookup:
            context_lookup[signature] = len(contexts)
            contexts.append(context)
        rows = []
        for row in report["table"]:
            controls = {k: row[k] for k in (
                "temperature_k", "potential_scale", "potential_v", "ph", "native_potential_scale",
                "native_potential_v", "reservoir", "activity", "activity_species", "temperature_evidence",
            ) if k in row}
            identity = json.dumps(controls, sort_keys=True, allow_nan=False)
            if identity not in lookup:
                lookup[identity] = len(conditions)
                conditions.append(controls)
            split = row.get("split", {})
            rows.append([lookup[identity], *(row.get(k) for k in fields), *(split.get(k) for k in split_fields)])
        candidate = {k: report[k] for k in (
            "status", "grid_sha256", "source_ranges", "total_conditions", "usable_conditions", "excluded_pages",
            "missing_ranges", "failed_indices", "conflict_indices", "duplicate_indices",
        ) if report.get(k) or k in ("total_conditions", "usable_conditions")}
        candidate.update(
            system_ref=(page.get("periodic_state") or {}).get("system_ref", task.get("system_ref")),
            parent_digests=record["parents"], source_sha256=digest, context=context_lookup[signature], rows=rows,
        )
        candidates[key] = candidate
    statuses = {entry["status"] for entry in candidates.values()}
    status = "ok" if statuses == {"ok"} else "unavailable" if statuses == {"unavailable"} else "partial"
    return dict(
        scope="independent_recorded_endpoints", status=status, scientific_qualification="not_evaluated",
        note="Use context and condition together. Shared coordinates do not establish model equivalence.",
        metric=options.metric, species=options.species, axis=options.axis,
        columns=["condition", *fields, *split_fields], conditions=conditions, contexts=contexts, candidates=candidates,
    )
