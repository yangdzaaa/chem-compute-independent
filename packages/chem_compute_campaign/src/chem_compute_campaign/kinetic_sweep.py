"""Bounded pages of independent mean-field conditions."""

import json
from collections.abc import Callable
from hashlib import sha256
from itertools import product
from typing import Any, Literal, Self

from pydantic import Field, ValidationInfo, model_validator

from .kinetic_conditions import (
    Conditions,
    PotentialResponse,
    ReservoirActivities,
    Review,
    validate_reservoir_targets,
    with_reservoir_activities,
)
from .kinetic_handoff import Input, Name
from .kinetic_site_pool import project_pool, selected_pool, site_pools
from .open_kinetics import OpenNetwork, Positive, attach_neb_evidence


class TemperatureCase(Input):
    temperature_k: Positive
    species_g_ev: dict[Name, float]
    forward_barriers_ev: dict[Name, float] = Field(
        description="Every non-NEB step by TS. Omit steps bound to a reviewed NEB grid at this exact K."
    )
    evidence: Name


class ReservoirCase(ReservoirActivities):
    id: Name


class SweepGrid(Input):
    temperatures: list[TemperatureCase] = Field(default_factory=list, max_length=64)
    potentials_v: list[float] = Field(default_factory=list, max_length=256)
    ph_values: list[float] = Field(default_factory=list, max_length=256)
    reservoir_cases: list[ReservoirCase] = Field(default_factory=list, max_length=256)

    @model_validator(mode="after")
    def distinct_axis_values(self):
        for values in (
            [row.temperature_k for row in self.temperatures],
            self.potentials_v,
            self.ph_values,
            [row.id for row in self.reservoir_cases],
        ):
            if len(set(values)) != len(values):
                raise ValueError("duplicate_sweep_axis_value")
        return self


class SweepCursor(Input):
    version: Literal["chem.compute.kinetic-sweep.v1"]
    grid_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    offset: int = Field(ge=1)
    position_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def check_position(self):
        if self.position_sha256 != _position_hash(self.grid_sha256, self.offset):
            raise ValueError("kinetic_sweep_cursor_position_corrupted")
        return self


RATE_CONTROL = "degree_of_rate_control"
SELECTIVITY_CONTROL = "degree_of_selectivity_control"
CONTROL_METRICS = (RATE_CONTROL, SELECTIVITY_CONTROL)


def recorded_controls(review: dict[str, Any], metric: str) -> dict[str, dict[str, float]]:
    """Index measured sensitivities only. A missing perturbation is not zero control."""
    if review.get("status") != "consistent_sampled_endpoints" or review.get("control_unavailable"):
        return {}
    if metric == SELECTIVITY_CONTROL:
        return {name: values for name, values in review.get(metric, {}).items()
                if name in review.get("selectivity", {})}
    rates = dict(review.get("degree_of_product_rate_control", {}))
    if review.get("product") and review.get(RATE_CONTROL):
        rates[review["product"]] = review[RATE_CONTROL]
    return rates


class SweepPlot(Input):
    """Editable scatter plot for this page only. Omit failed points, never fill them with zero."""

    axis: Literal["potential_v", "ph", "temperature_k", "activity"]
    activity_species: Name | None = Field(
        default=None, description="For axis=activity only: a species explicitly varied in reservoir_cases.activities.",
    )
    metric: Literal[
        "coverage", "reservoir_production_per_site_s", "reservoir_formation_per_site_s", "net_product_selectivity",
        "degree_of_rate_control", "degree_of_selectivity_control", "site_fraction",
    ]
    species: Name
    site_pool: Name | None = Field(
        default=None, description="site_fraction only: original site pool for species amount * pool weight / capacity. "
        "Use coverage for the unweighted molecular amount per reference site.",
    )
    transition_state: Name | None = None
    products: list[Name] | None = None
    electron_equivalents: dict[Name, Positive] | None = None

    def resolved(self, context: dict[str, Any]) -> Self:
        if (self.metric == "site_fraction") != (self.site_pool is not None):
            raise ValueError("site_pool_required_only_for_site_fraction")
        if (self.axis == "activity") != (self.activity_species is not None):
            raise ValueError("activity_species_required_only_for_activity_axis")
        if (self.metric in CONTROL_METRICS) != (self.transition_state is not None):
            raise ValueError("transition_state_required_only_for_control_metrics")
        if self.metric != "net_product_selectivity":
            if self.products is not None or self.electron_equivalents is not None:
                raise ValueError("product_set_requires_net_product_selectivity")
            return self
        products = self.products if self.products is not None else context.get("review_products")
        if products is None and self.electron_equivalents:
            products = list(self.electron_equivalents)
        if not products or len(products) < 2 or len(set(products)) != len(products) or self.species not in products:
            raise ValueError("selectivity_requires_distinct_products_including_target")
        if self.electron_equivalents is not None and self.electron_equivalents.keys() != set(products):
            raise ValueError("electron_equivalents_must_match_all_listed_products")
        return self.model_copy(update={"products": products})

    def split_basis(self) -> dict[str, Any]:
        if self.metric != "net_product_selectivity":
            return {}
        basis = ("electron_equivalents_of_listed_net_products" if self.electron_equivalents
                 else "molar_net_production_of_listed_products")
        unit = "electron equivalents/(reference site s)" if self.electron_equivalents else "1/(reference site s)"
        return dict(basis=basis, denominator_unit=unit, products=self.products,
                    electron_equivalents=self.electron_equivalents)

    def project(self, row: dict[str, Any]) -> dict[str, Any]:
        if self.axis == "activity":
            # Only actual controls are an abscissa. Neither a case name nor an
            # inferred pressure conversion is evidence of a varied activity.
            value = row.get("reservoir", {}).get("activities", {}).get(self.activity_species)
            row = dict(row, activity=value, activity_species=self.activity_species)
            if value is None:
                row.setdefault("reason", "reservoir_activity_not_recorded")
        if self.metric in CONTROL_METRICS and self.transition_state and "prediction" in row:
            prediction = row["prediction"]
            if self.metric in prediction:  # Already reduced by a read-only snapshot inspection.
                return row
            review = prediction.get("steady_review", {})
            value = recorded_controls(review, self.metric).get(self.species, {}).get(self.transition_state)
            metadata = dict(review_status=review.get("status"), transition_state=self.transition_state,
                            step_ev=review.get("step_ev"))
            probe = review.get("control_probe", {})
            if self.species in probe.get("baseline_net_per_site_s", {}):
                # A row contains the requested TS only, never every derivative
                # on the network. Old snapshots retain their original scope.
                metadata["step_ev"] = probe["step_ev"]
                metadata["baseline_net_per_site_s"] = probe["baseline_net_per_site_s"][self.species]
                metadata["baseline_resolution_per_site_s"] = probe["baseline_resolution_per_site_s"][self.species]
                channel = probe["channels"].get(self.transition_state, {})
                metadata["control_probe"] = dict(
                    parameter=probe["parameter"], products=probe["products"],
                    baseline_net_per_site_s=probe["baseline_net_per_site_s"], **channel,
                )
                for side in ("lowered", "raised"):
                    if side in channel:
                        metadata[f"{side}_net_per_site_s"] = channel[side]["net_per_site_s"][self.species]
                if "perturbation_failure" in review:
                    metadata["perturbation_failure"] = review["perturbation_failure"]
            if self.metric == SELECTIVITY_CONTROL:
                metadata["net_molar_products"] = sorted(review.get("selectivity", {}))
            if value is None:
                reason = review.get("control_unavailable") or "control_not_recorded_for_product_and_ts"
                if not review:
                    reason = "steady_review_not_recorded"
                elif review.get("status") != "consistent_sampled_endpoints":
                    reason = "steady_review_" + review.get("status", "unavailable")
                return dict(row, reason=reason, **metadata)
            return dict(row, prediction={**prediction, self.metric: {self.species: value}}, **metadata)
        if self.metric != "net_product_selectivity" or not self.products:
            return row
        from .kinetic_product_split import project_split

        return project_split(row, self.products, self.electron_equivalents)

    def value_axis(self) -> tuple[str, str]:
        if self.metric in CONTROL_METRICS:
            label = "Net rate control" if self.metric == RATE_CONTROL else "Net molar selectivity control"
            return f"{label}: {self.transition_state}", "dimensionless"
        if self.metric == "site_fraction":
            return f"Share of {self.site_pool} sites: {self.species}", "fraction"
        if self.metric == "coverage":
            return "Surface amount", "1/reference site"
        if self.metric == "reservoir_formation_per_site_s":
            return "Gross formation", "1/(reference site s)"
        if self.metric == "net_product_selectivity":
            label = "Net electron-equivalent share" if self.electron_equivalents else "Net molar share"
            return label, "fraction"
        return "Net production", "1/(reference site s)"


class SweepPage(Input):
    plot: SweepPlot | None = None
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=16, ge=1, le=64)
    detail: Literal["summary", "full"] = "summary"
    cursor: SweepCursor | None = None

    @model_validator(mode="after")
    def validate_selection(self):
        if self.detail == "full" and self.limit != 1:
            raise ValueError("full_sweep_detail_requires_one_condition")
        if self.cursor is not None and self.offset:
            raise ValueError("choose_sweep_cursor_or_offset")
        return self


class SweepNetwork(OpenNetwork):
    """Resolved open network for independent conditions.

    Before validation the microkinetics handoff can take periodic_state with
    system_ref, a complete free_energy receipt and species (one name, or a
    list matching all its surface states). List mode can supply absent surface
    records. Use reference rows, not shifted plot energies; omit bound g_ev.
    Set handoff.inherit_periodic_context=true to declare all species and steps
    share their unit, method, reference and temperature. A signed CHE profile
    can also supply the reference origin; target conditions remain explicit.
    A step may obtain forward_barrier_ev from the same reviewed
    steps[].neb handoff as a single condition, before schema validation.
    """

    che: Conditions | None = None
    potential_response: PotentialResponse | None = None
    condition_sweep: SweepGrid
    steady_review: Review | None = None
    page: SweepPage = Field(default_factory=SweepPage)

    @model_validator(mode="after")
    def check_conditions(self, info: ValidationInfo) -> Self:
        grid = self.condition_sweep
        if self.che and self.potential_response:
            raise ValueError("potential_energy_grid_cannot_reapply_CHE")
        if grid.potentials_v and not (self.che or self.potential_response):
            raise ValueError("sweep_potential_axis_requires_electrochemical_convention")
        if grid.ph_values and not self.che:
            raise ValueError("sweep_ph_axis_requires_CHE")
        if grid.temperatures and self.potential_response:
            raise ValueError("potential_response_sweep_is_isothermal")
        convention = self.che or self.potential_response
        if convention and not grid.temperatures and any(
            row.temperature_k != convention.temperature_k
            for row in (*self.species.values(), *self.steps)
        ):
            raise ValueError("sweep_electrochemical_temperature_mismatch")
        validate_reservoir_targets(self, grid.reservoir_cases)
        linked = (info.context or {}).get("neb_ts", set())
        for row in grid.temperatures:
            if linked.intersection(row.forward_barriers_ev):
                raise ValueError("duplicate_neb_temperature_barrier")
            if row.species_g_ev.keys() != self.species.keys() or set(row.forward_barriers_ev) != {
                step.ts for step in self.steps if step.ts not in linked
            }:
                raise ValueError("sweep_temperature_requires_complete_species_and_barrier_energies")
        return self


def _temperature_document(
    base: dict[str, Any], case: TemperatureCase | None, channels: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Join a measured grid row by exact K. Never transfer the reference T's H, S or rates."""
    if case is None:
        return base, channels
    t = case.temperature_k
    barriers = case.forward_barriers_ev.copy()
    selected = {}
    for ts, channel in channels.items():
        grid = channel["thermal_grid"]
        rates = grid["network_tst"]["rows"]
        index = next((i for i, r in enumerate(rates) if r["temperature_k"] == t), None)
        if index is None:
            raise ValueError(f"neb_sweep_requires_matched_temperature_specific_barriers:{ts}:{t}")
        rate = rates[index]
        if rate["status"] != "review":
            raise ValueError(f"neb_temperature_unresolved:{ts}:{t}:{rate['reason']}")
        terms = grid["rows"][index]
        ends = channel["source_endpoint_species"]
        delta = case.species_g_ev[ends["final"]] - case.species_g_ev[ends["initial"]]
        if channel["network_forward_source_direction"] == "reverse":
            delta = -delta
        adjustment = rate["reaction_free_energy_ev"] - delta
        if abs(adjustment) > channel["tolerance_ev"]:
            raise ValueError(f"network_neb_free_energy_mismatch:{ts}:{t}")
        barriers[ts] = rate["forward_barrier_ev"]
        selected[ts] = dict(
            {k: channel[k] for k in (
                "status", "qualification_id", "transition_image_id", "energy_convention",
                "electronic_path_checked", "path_review", "downhill_relaxations_verified", "frequency_sha256",
                "excluded_imaginary_mode_index", "constant_potential_barrier", "tolerance_ev",
                "zero_point_from_modes_checked", "full_frequency_modes_checked", "reference_state_source",
                "network_forward_source_direction", "source_endpoint_species",
            )},
            scope=grid["scope"], basis=grid["basis"], temperature_k=t, thermal_grid_index=index,
            forward=terms["forward"], reverse=terms["reverse"], network_tst=rate,
            network_reaction_ev=delta, reverse_barrier_adjustment_ev=adjustment,
        )
    return dict(
        base,
        species={
            name: dict(row, temperature_k=t, g_ev=case.species_g_ev[name])
            for name, row in base["species"].items()
        },
        steps=[
            dict(row, temperature_k=t, forward_barrier_ev=barriers[row["ts"]])
            for row in base["steps"]
        ],
    ), selected


def _position_hash(grid_sha256, offset):
    return sha256(f"chem.compute.kinetic-sweep.v1:{grid_sha256}:{offset:d}".encode()).hexdigest()


def _condition_context(cfg: SweepNetwork) -> dict[str, Any]:
    """Keep the reservoir origin on summary pages as well as full predictions."""
    step = cfg.steps[0]
    context: dict[str, Any] = dict(
        method_profile=step.method_profile, reference_state=step.reference_state, time_s=cfg.time_s,
    )
    if cfg.steady_review and cfg.steady_review.products:
        context["review_products"] = cfg.steady_review.products
    if cfg.che:
        context.update(
            model=cfg.che.model, potential_scale=cfg.che.convention.potential_scale,
            potential_reference_scale=cfg.che.convention.potential_reference_scale,
            potential_reference_v=cfg.che.potential_reference_v, ph_reference=cfg.che.ph_reference,
            reference_ref=cfg.che.reference_ref,
        )
    elif cfg.potential_response:
        response = cfg.potential_response
        context.update(
            model=response.model, potential_scale=response.potential_scale,
            potential_reference_scale=response.potential_scale,
            potential_reference_v=response.reference_potential_v,
        )
    return context


def _series_labels(row: dict[str, Any], axis: str, scale: str | None) -> tuple[str, ...]:
    # One independent series per fixed physical condition. Never join
    # samples across a pH, temperature, potential or activity change.
    labels = []
    if axis != "temperature_k":
        labels.append(f"{row['temperature_k']} K")
    if axis != "ph" and row["ph"] is not None:
        labels.append(f"pH {row['ph']}")
    if axis != "potential_v" and row["potential_v"] is not None:
        labels.append(f"{row['potential_v']} V vs {scale}")
    if axis == "activity":
        controls = row["reservoir"]["activities"]
        labels.extend(f"a({key})={controls[key]}" for key in sorted(controls) if key != row["activity_species"])
    elif "reservoir" in row:
        labels.append(f"reservoir: {row['reservoir']['id']}")
    return tuple(labels)


def _page_plot(
    plot: SweepPlot, rows: list[dict[str, Any]], context: dict[str, Any], grid_sha256: str, total: int,
    *, overlay_products: bool = False, variant_context: dict[str, Any] | None = None,
    comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSeriesStyle,
        PlotSource,
        ScientificPlot,
    )

    plot = plot.resolved(context)
    context = {**context, **plot.split_basis()}
    scale = context.get("potential_scale")
    axes = {
        "potential_v": (f"Potential vs {scale}", "V"),
        "temperature_k": ("Temperature", "K"),
        "ph": ("pH", None),
        "activity": (f"Activity of {plot.activity_species}", "dimensionless"),
    }
    x_label, x_unit = axes[plot.axis]
    y_label, y_unit = plot.value_axis()
    if "barrier_contrast" in context and not overlay_products:
        y_label += " (variant - baseline)"
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    omitted = []
    for original in rows:
        row = original if "barrier_contrast" in context else plot.project(original)
        if plot.site_pool:
            row = project_pool(row, context, plot.species)
        prediction = row.get("prediction", {})
        if row[plot.axis] is None or plot.species not in prediction.get(plot.metric, {}):
            omitted.append(row["index"])
            continue
        groups.setdefault(_series_labels(row, plot.axis, scale), []).append(row)
    report: dict[str, Any] = dict(
        **plot.model_dump(exclude_none=True), scope="returned_page", omitted_indices=omitted, total_conditions=total,
    )
    if plot.metric == "net_product_selectivity":
        report.update(plot.split_basis())
    if not groups:
        return dict(report, status="unavailable", reason="no_evaluated_points_for_axis_and_species")
    # At constant RHE a paired transfer can give identical curves at
    # different pH. Distinguish coincident markers without moving points.
    styles = (
        PlotSeriesStyle(marker="circle", marker_size_pt=13),
        PlotSeriesStyle(marker="square", marker_size_pt=7),
        PlotSeriesStyle(marker="triangle", marker_size_pt=10),
        PlotSeriesStyle(marker="cross", marker_size_pt=9),
        PlotSeriesStyle(marker="diamond", marker_size_pt=11),
    )
    datasets = []
    products = plot.products if overlay_products and plot.products else [plot.species]
    roles = ["baseline", "variant"] if overlay_products and variant_context else [""]
    if overlay_products:
        report["series_values"] = "absolute_net_product_shares"
    for i, ((group_labels, group), role, species) in enumerate(product(groups.items(), roles, products), 1):
        points, sources = [], {}
        grid = context["barrier_contrast"]["variant_grid_sha256"] if role == "variant" else grid_sha256
        reference = dict(grid_sha256=grid, metric=plot.metric, species=species)
        if role:
            reference["model_role"] = role
        point_context = context
        if role == "variant" and variant_context:
            point_context = {**variant_context, **plot.split_basis(), "barrier_contrast": context["barrier_contrast"]}
        for entry in group:
            row = entry[role] if role else entry
            point_id = str(row["index"])
            if overlay_products:
                # Only paired observations reach this branch for a barrier contrast.
                # Retain native indices and controls; never label a delta as a product share.
                split = row["split"]
                value = split["fractions"][species]
                source = {k: v for k, v in row.items() if k not in {"prediction", "split", "value"}}
                source.update({k: split[k] for k in (
                    "leader", "lead_status", "denominator_per_site_s", "sampled_endpoints_support",
                ) if k in split})
                source.update(net_per_site_s=split["net_per_site_s"][species], fraction=value,
                              steady_window=row.get("steady_window", row.get("prediction", {}).get("steady_window")))
                if role:
                    source.update(baseline_index=entry["baseline"]["index"], variant_index=entry["variant"]["index"])
            else:
                prediction = row["prediction"]
                value = prediction[plot.metric][plot.species]
                source = {k: v for k, v in row.items() if k != "prediction"}
                source["steady_window"] = prediction["steady_window"]
            points.append(PlotPoint(point_id=point_id, x=row[plot.axis], y=value))
            sources[point_id] = {**point_context, **source}
        label = ", ".join(group_labels) or species
        if overlay_products:
            label = ", ".join((species, *group_labels))
            if role:
                label = f"{role}: {label}"
        if "barrier_contrast" in context or "barrier_hypothesis" in context:
            label = f"Barrier hypothesis: {label}"
        datasets.append(PlotDataset(
            dataset_id=f"series-{i}", label=label,
            x_unit=x_unit, y_unit=y_unit, points=points, style=styles[(i - 1) % len(styles)],
            source=PlotSource(
                source_ref=reference, point_sources=sources,
                analysis_input_identity={"comparison": comparison} if comparison and i == 1 else {},
                data_note="Independent endpoints; not proof of steady state.",
            ),
        ))
    subject = "Net product shares" if overlay_products else plot.species
    scope = f"{len(rows) - len(omitted)}/{total} conditions"
    document = ScientificPlot(
        figure_id=f"kinetic-sweep-{rows[0]['index']}", kind="scatter",
        title=f"{subject} at {context['time_s']} s ({scope})",
        x_axis=PlotAxis(label=x_label, unit=x_unit), y_axis=PlotAxis(label=y_label, unit=y_unit),
        datasets=datasets,
    )
    return dict(report, status="partial" if omitted else "ok",
                document=document.model_dump(mode="json"), figure_identity=document.identity())


def sweep_base(cfg: SweepNetwork) -> tuple[dict[str, Any], str]:
    """Canonical base model and physical grid identity for solving or replay."""
    canonical = cfg.model_dump(mode="json")
    # Presentation choices cannot change a physical grid or invalidate an existing cursor.
    canonical["page"] = SweepPage().model_dump(mode="json", exclude={"plot"})
    if not cfg.condition_sweep.reservoir_cases:
        del canonical["condition_sweep"]["reservoir_cases"]
    if cfg.steady_review is None:
        del canonical["steady_review"]
    serialized = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # Match the canonical identity's mapping order in floating-point accumulation.
    base = json.loads(serialized)
    for key in ("condition_sweep", "page", "che", "potential_response"):
        del base[key]
    return base, sha256(serialized).hexdigest()


def prepare_sweep(
    data: dict[str, Any],
) -> tuple[SweepNetwork, dict[str, Any], str, dict[str, Any]]:
    """Resolve reviewed surface hops once, before typed grid validation."""
    bindings = [s["neb"] for s in data.get("steps", []) if isinstance(s, dict) and "neb" in s]
    evidence: dict[str, Any] = {}
    if bindings:
        from .periodic_handoff import bind_neb

        if "potential_response" in data:
            raise ValueError("potential_energy_grid_cannot_reapply_CHE_or_NEB")
        bind: Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]] = bind_neb
        data, evidence = bind(data)
        if (data.get("condition_sweep") or {}).get("temperatures") and any(
            "thermal_grid" not in channel for channel in evidence.values()
        ):
            raise ValueError("neb_sweep_requires_matched_temperature_specific_barriers")
    cfg = SweepNetwork.model_validate(data, context={"neb_ts": set(evidence)})
    base, digest = sweep_base(cfg)
    if bindings:
        # Do not page across different evidence with coincidentally equal barriers.
        source = json.dumps([digest, bindings], sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = sha256(source.encode()).hexdigest()
    return cfg, base, digest, evidence


def _neb_summary(cfg: SweepNetwork, channels: dict[str, Any]) -> dict[str, Any]:
    # Report the reference barriers, not a coverage-dependent instantaneous rate.
    result = {}
    for step in cfg.steps:
        if step.ts not in channels:
            continue
        evidence = channels[step.ts]
        result[step.ts] = dict(
            qualification_id=evidence["qualification_id"],
            source_endpoint_species=evidence["source_endpoint_species"],
            network_forward_source_direction=evidence["network_forward_source_direction"],
            temperature_k=step.temperature_k, reaction_free_energy_ev=evidence["network_reaction_ev"],
            forward_barrier_ev=step.forward_barrier_ev,
            reverse_barrier_ev=step.forward_barrier_ev - evidence["network_reaction_ev"],
            reverse_barrier_adjustment_ev=evidence["reverse_barrier_adjustment_ev"],
            constant_potential_barrier=False,
        )
    return dict(scope="reference_barriers", rate_model="Eyring", prefactor="k_B*T/h",
                transmission_coefficient=1.0, channels=result)


def condition_sweep(data, solve):
    """Solve just the selected Cartesian product slice, starting each condition independently."""
    cfg, base, grid_sha256, channels = prepare_sweep(data)
    context = _condition_context(cfg)
    grid, page = cfg.condition_sweep, cfg.page
    pools = site_pools(base)
    plot_context = context
    if page.plot and page.plot.site_pool:
        plot_context = {**context, **selected_pool(pools, page.plot.site_pool, page.plot.species)}
    cases = grid.temperatures or [None]
    convention = cfg.che or cfg.potential_response
    potentials = grid.potentials_v or [convention.potential_v if convention else None]
    ph_values = grid.ph_values or [cfg.che.ph if cfg.che else None]
    reservoirs = grid.reservoir_cases or [None]
    per_potential = len(ph_values) * len(reservoirs)
    per_temperature = len(potentials) * per_potential
    total = len(cases) * per_temperature
    version = "chem.compute.kinetic-sweep.v1"
    if page.cursor and page.cursor.grid_sha256 != grid_sha256:
        raise ValueError("kinetic_sweep_cursor_does_not_match_input_grid")
    start = page.cursor.offset if page.cursor else page.offset
    if start >= total:
        raise ValueError("kinetic_sweep_offset_outside_grid")
    stop = min(start + page.limit, total)
    by_temperature = {}
    rows = []
    for index in range(start, stop):
        ti, rest = divmod(index, per_temperature)
        vi, rest = divmod(rest, per_potential)
        pi, ri = divmod(rest, len(reservoirs))
        case, voltage, ph, reservoir = cases[ti], potentials[vi], ph_values[pi], reservoirs[ri]
        t = case.temperature_k if case else cfg.steps[0].temperature_k
        row: dict[str, Any] = {
            "index": index,
            "temperature_k": t,
            "potential_v": voltage,
            "potential_scale": context.get("potential_scale"),
            "ph": ph,
            "temperature_evidence": case.evidence if case else None,
        }
        if reservoir is not None:
            row["reservoir"] = reservoir.model_dump()
        try:
            if ti not in by_temperature:
                by_temperature[ti] = _temperature_document(base, case, channels)
            template, selected = by_temperature[ti]
            document = template.copy()
            if reservoir is not None:
                document = with_reservoir_activities(document, reservoir)
            if convention:
                local = dict(convention.model_dump(exclude_none=True), potential_v=voltage)
                if case is not None:
                    local["temperature_k"] = case.temperature_k
                if cfg.che:
                    document["che"] = dict(local, ph=ph)
                else:
                    document["potential_response"] = local
            if case and selected:
                row["neb_barriers_ev"] = {
                    ts: dict(forward=ev["network_tst"]["forward_barrier_ev"],
                             reverse=ev["network_tst"]["forward_barrier_ev"] - ev["network_reaction_ev"],
                             thermal_grid_index=ev["thermal_grid_index"])
                    for ts, ev in selected.items()
                }
            prediction = solve(document)
            if channels and page.detail == "full":
                attach_neb_evidence(prediction, selected)
            row["status"] = "evaluated"
            row["prediction"] = (
                prediction
                if page.detail == "full"
                else {
                    key: prediction[key]
                    for key in (
                        "coverage",
                        "reservoir_production_per_site_s",
                        "residual_s_inv",
                        "residual_resolution_s_inv",
                        "residual_within_tolerance",
                        "steady_window",
                    )
                }
            )
            if page.detail == "summary":
                for field in ("reservoir_formation_per_site_s", "flux_resolution_per_site_s"):
                    if field in prediction:
                        row["prediction"][field] = prediction[field]
            if page.detail == "summary" and prediction.get("film_boundary"):
                row["prediction"]["film_activities"] = {
                    name: boundary["activity"]
                    for name, boundary in prediction["film_boundary"].items()
                }
            if page.detail == "summary" and "integrated_balance_error" in prediction:
                row["prediction"]["integrated_balance_error"] = prediction["integrated_balance_error"]
            if page.detail == "summary" and "steady_review" in prediction:
                row["prediction"]["steady_review"] = {
                    key: value for key, value in prediction["steady_review"].items()
                    if key not in {"starts", "production_selectivity_covariance"}
                }
        except (ValueError, ArithmeticError) as exc:
            row.update(status="failed", reason=str(exc))
        rows.append(row)
    cursor = (
        SweepCursor(
            version=version,
            grid_sha256=grid_sha256,
            offset=stop,
            position_sha256=_position_hash(grid_sha256, stop),
        )
        if stop < total
        else None
    )
    return dict(
        type="open_condition_sweep",
        kind="prediction",
        grid_sha256=grid_sha256,
        total_conditions=total,
        offset=start,
        attempted_conditions=len(rows),
        evaluated_conditions=sum(row["status"] == "evaluated" for row in rows),
        failed_conditions=sum(row["status"] == "failed" for row in rows),
        normalization="per_reference_site",
        scientific_qualification="not_evaluated",
        conditions=rows,
        condition_context=context, site_pools=pools,
        **({"neb_reference": _neb_summary(cfg, channels)} if channels else {}),
        **({"plot": _page_plot(page.plot, rows, plot_context, grid_sha256, total)} if page.plot else {}),
        next_cursor=cursor.model_dump() if cursor else None,
    )
