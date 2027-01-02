"""Read supplied Cantera isotherms or transient samples without reloading the mechanism."""

import csv
import io
import math
from itertools import pairwise
from typing import Annotated, Any, Literal

from chem_compute_core.scientific_plot import (
    PlotAxis,
    PlotDataset,
    PlotFont,
    PlotPoint,
    PlotSeriesStyle,
    PlotSource,
    PlotStyle,
    ScientificPlot,
)
from pydantic import BaseModel, ConfigDict, Field

from .cantera_archive import ArchiveReference, bind_prediction
from .kinetic_handoff import Input, Name, integrate_samples
from .kinetics_inference_forward import digest

_CARBON = "carbon_atom_share_of_listed_net_gas_products"


class CanteraRatePlot(Input):
    metric: Literal["net_rate", "selectivity", "carbon_share"] = Field(
        default="net_rate",
        description="Selectivity is molar. carbon_share weights all listed carbon products by mechanism C counts. "
        "Neither denominator is narrowed by the displayed species.",
    )
    prediction: dict | ArchiveReference = Field(
        description='Full cantera_surface or instantaneous cantera_gas (net_rate only) required_followups[0] or {"archive":{"path":"run.json"}}. '
        'Reuse returned prediction_archive as archive to pin project and file.'
    )
    species: list[Name] | None = Field(
        default=None, min_length=1,
        description="Default: recorded product list. For net_rate also request feed species by name.",
    )


class _Recorded(BaseModel):
    # Read only the fields needed for this projection, not a second solver input.
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class _Steady(_Recorded):
    requested: bool
    status: Literal["within_tolerance", "unresolved"]
    residual_s_inv: float = Field(ge=0)
    residual_resolution_s_inv: float = Field(ge=0)
    tolerance_s_inv: float = Field(gt=0)


class _Rates(_Recorded):
    gas_species_net_production: dict[str, float]
    gas_flux_resolution: dict[str, Annotated[float, Field(ge=0)]]


class _StandardState(_Recorded):
    model_config = ConfigDict(extra="allow")
    gas_pressure_pa: float = Field(gt=0)
    gas_composition: dict[str, Annotated[float, Field(ge=0, le=1)]] = Field(min_length=1)


class _Feed(_Rates):
    pressure_pa: float = Field(gt=0)
    mole_fractions: dict[str, Annotated[float, Field(gt=0, le=1)]]


class _Endpoint(_Recorded):
    feed: _Feed | None = None
    status: Literal["evaluated"]
    temperature_k: float = Field(gt=0)
    transient_horizon_s: float | None = Field(default=None, gt=0)
    surface_source_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    carbon_source_sha256: str | None = None
    steady: _Steady
    selectivity: dict[str, float] | None = None
    element_balance_error: dict[str, float] | None = None
    gas_species_net_production: dict[str, float] = Field(min_length=1)
    gas_flux_resolution: dict[str, Annotated[float, Field(ge=0)]]
    gas_flux_status: dict[str, Literal["unresolved", "net_production", "net_consumption"]]


class _Failure(_Recorded):
    status: Literal["failed"]
    temperature_k: float = Field(gt=0)
    reason: str


class _Comparison(_Recorded):
    sampling: Literal["independent_isotherms_same_initial_coverages_and_fixed_feed"]
    endpoint_kind: Literal["transient", "steady_solve"]
    transient_horizon_s: float = Field(gt=0)
    reference_temperature_k: float = Field(gt=0)
    rate_units: Literal["kmol_m^-2_s^-1"]
    conditions: list[_Endpoint | _Failure] = Field(min_length=2)
    failed: int


class _Provenance(_Recorded):
    mechanism_file_sha256: dict[str, Annotated[str, Field(pattern="^[0-9a-f]{64}$")]]


class _Sample(_Recorded):
    time_s: float = Field(ge=0)


class _SurfaceRecord(_Recorded):
    type: Literal["cantera_surface_transient"]
    kind: Literal["prediction"]
    engine: Literal["Cantera"]
    cantera_version: str
    mechanism: str
    gas_phase: str
    surface_phase: str
    temperature_k: float
    endpoint_kind: str
    initial_coverages: dict[str, float]
    product_carbon_atoms: dict[str, Annotated[float, Field(ge=0)]] | None = None
    selectivity_basis: str | None = None
    units: dict[str, str]
    provenance: _Provenance
    standard_state: _StandardState
    rates: _Rates | None = None


class _Prediction(_SurfaceRecord):
    temperature_comparison: _Comparison
    history: list[_Sample] = Field(min_length=1)


class _TransientSample(_Sample):
    rates: _Rates


class _History(_SurfaceRecord):
    history: list[_TransientSample] = Field(min_length=1)


class _SteadyPlan(Input):
    """Read-only next trial for each failing terminal pair, in input order. Never resume or submit."""

    next_time_s: float = Field(gt=0, description="Absolute horizon from the original initial state.")
    max_solves: int = Field(ge=0)
    max_total_time_s: float = Field(ge=0, description="Sum of proposed full simulated horizons, not wall time.")
    max_rate_drift_kmol_m2_s: float = Field(gt=0, description="Absolute drift allowed per selected gas species.")


class _CoverageCheck(_Recorded):
    max_abs_coverage_derivative_s_inv: float = Field(ge=0)
    residual_resolution_s_inv: float = Field(ge=0)


def _steady_trial(record, raw, plan, species, proposed):
    from .cantera_kinetics import CanteraSurfaceInput

    if record.endpoint_kind != "transient":
        return dict(status="unavailable", reason="separate_steady_solve_not_a_history_sample")
    if record.units.get("coverage_derivative") != "s^-1" or record.units.get("coverages") != "fraction_of_surface_sites":
        return dict(status="unavailable", reason="coverage_units_required")
    check = _Steady.model_validate(raw.get("steady"))
    pair = record.history[-2:]
    residuals = [_CoverageCheck.model_validate(row["rates"]) for row in raw["history"][-2:]]
    last = residuals[-1]
    if (check.requested or last.max_abs_coverage_derivative_s_inv != check.residual_s_inv
            or last.residual_resolution_s_inv != check.residual_resolution_s_inv
            or (check.status == "within_tolerance") != (
                max(check.residual_s_inv, check.residual_resolution_s_inv) <= check.tolerance_s_inv)):
        return dict(status="unavailable", reason="inconsistent_terminal_coverage_check")
    start, end = pair
    drift = {name: abs(end.rates.gas_species_net_production[name] - start.rates.gas_species_net_production[name])
             for name in species}
    floor = {name: sum(point.rates.gas_flux_resolution[name] for point in pair) for name in species}
    peak = max(max(r.max_abs_coverage_derivative_s_inv, r.residual_resolution_s_inv) for r in residuals)
    row = dict(sample_times_s=[start.time_s, end.time_s], max_residual_or_resolution_s_inv=peak,
               tolerance_s_inv=check.tolerance_s_inv, rate_drift_kmol_m2_s=drift,
               rate_resolution_sum_kmol_m2_s=floor,
               terminal_net_rate_kmol_m2_s={name: end.rates.gas_species_net_production[name] for name in species})
    if max(floor.values()) > plan.max_rate_drift_kmol_m2_s:
        return dict(row, status="unavailable", reason="drift_tolerance_below_rate_resolution")
    if peak <= check.tolerance_s_inv and max(drift.values()) <= plan.max_rate_drift_kmol_m2_s:
        return dict(row, status="within_tolerance")
    if plan.next_time_s <= end.time_s:
        return dict(row, status="deferred", reason="later_horizon_required")
    if proposed >= plan.max_solves or (proposed + 1) * plan.next_time_s > plan.max_total_time_s:
        return dict(row, status="deferred", reason="solve_or_simulated_time_budget")
    mechanism = record.mechanism
    policy = raw["provenance"].get("configuration_policy")
    if policy == "sha256_bound_self_contained_project_yaml":
        mechanism = dict(path=mechanism, sha256=record.provenance.mechanism_file_sha256[mechanism])
    elif policy != "allowlisted_bundled_mechanism":
        return dict(row, status="unavailable", reason="mechanism_source_required")
    state = record.standard_state
    midpoint = end.time_s + (plan.next_time_s - end.time_s) / 2
    if not end.time_s < midpoint < plan.next_time_s:
        return dict(row, status="deferred", reason="later_horizon_required")
    cfg = CanteraSurfaceInput(
        mechanism=mechanism, gas_phase=record.gas_phase, surface_phase=record.surface_phase,
        temperature_k=record.temperature_k, pressure_pa=state.gas_pressure_pa, gas_mole_fractions=state.gas_composition,
        surface_coverages=record.initial_coverages, expected_site_density_mol_cm2=state.site_density_mol_cm2,
        time_s=plan.next_time_s, sample_times_s=[end.time_s, midpoint],
        steady_tolerance_s_inv=check.tolerance_s_inv, selectivity_products=list(record.product_carbon_atoms or {}),
    )
    return dict(row, status="proposed", handoff=dict(cantera_surface=cfg.model_dump(mode="json")))


class CanteraHistoryWindow(Input):
    """Approximate signed amounts per area at each recorded reference temperature, not yields."""

    prediction: dict | ArchiveReference = Field(description="Original cantera_surface required_followups[0] or project archive.")
    compare_prediction: dict | ArchiveReference | None = Field(
        default=None, description="Optional second history at matched feed, mechanism and initial coverages. "
        "Compare full integration against exact common samples without interpolation."
    )
    species: list[Name] = Field(min_length=1, description="Distinct gas species, including any consumed feed.")
    product_pair: list[Name] | None = Field(
        default=None, min_length=2, max_length=2,
        description="Two distinct entries in species. Report molar fractions within this pair only, "
        "separately for resolved positive end net rates and integrated net amounts.",
    )
    steady_plan: _SteadyPlan | None = Field(default=None, description="Review the last two saved samples of each "
        "full history, independent of the integration window. Only propose bounded new transient trials.")
    plot_pair: bool = Field(default=False, description="Editable temperature plot of both products' "
                            "end and cumulative molar fractions; requires product_pair.")
    start_s: float = Field(ge=0, description="Exact recorded sample time. Zero must have been sampled.")
    end_s: float = Field(gt=0, description="Later recorded sample time, not a subsequent steady solve.")
    formula: Literal["trapezoid"] = Field(description="Sum (r[i]+r[i+1])/2 * (t[i+1]-t[i]) over saved history.")


def checked_history(prediction: dict[str, Any]) -> tuple[_History, list[float]]:
    result = _History.model_validate(prediction)
    if (result.temperature_k <= 0 or result.units.get("temperature") != "K"
            or result.units.get("pressure") != "Pa"
            or result.units.get("gas_net_interface_production") != "kmol_m^-2_s^-1"
            or result.units.get("gas_flux_resolution") != "kmol_m^-2_s^-1"
            or result.mechanism not in result.provenance.mechanism_file_sha256
            or result.endpoint_kind not in {"transient", "steady_solve"}):
        raise ValueError("inconsistent_cantera_history_context")
    if result.endpoint_kind == "transient" and result.rates != result.history[-1].rates:
        raise ValueError("inconsistent_cantera_history_endpoint")
    times = [sample.time_s for sample in result.history]
    if any(b <= a for a, b in pairwise(times)):
        raise ValueError("cantera_history_times_must_increase")
    return result, times


def _recorded_window(request, prediction):
    result, times = checked_history(prediction)
    if request.start_s >= request.end_s or request.start_s not in times or request.end_s not in times:
        raise ValueError("choose_two_increasing_recorded_cantera_sample_times")
    window = result.history[times.index(request.start_s):times.index(request.end_s)+1]
    feed = result.standard_state.gas_composition
    names = request.species
    if (len(set(names)) != len(names) or not set(names) <= feed.keys()
            or any(not set(names) <= sample.rates.gas_species_net_production.keys()
                   or not set(names) <= sample.rates.gas_flux_resolution.keys() for sample in window)):
        raise ValueError("choose_distinct_gas_species_recorded_throughout_window")

    return result, window


def _pair_distribution(pair, values, floors, unit):
    from .cantera_kinetics import _selectivity

    unavailable = {
        k: "net_consumption" if values[k] < -floors[k] else "unresolved"
        for k in pair if values[k] <= floors[k]
    }
    return dict(
        denominator_species=pair, denominator=math.fsum(values[k] for k in pair), denominator_unit=unit,
        molar_fractions=None if unavailable else _selectivity(pair, values, floors),
        unavailable=unavailable,
    )


def _integrals(window, request):
    names = request.species
    gaps = [b.time_s - a.time_s for a, b in pairwise(window)]
    amounts = {k: integrate_samples([p.rates.gas_species_net_production[k] for p in window], gaps) for k in names}
    floors = {k: integrate_samples([p.rates.gas_flux_resolution[k] for p in window], gaps) for k in names}
    if not all(math.isfinite(v) for v in (*amounts.values(), *floors.values())):
        raise ValueError("nonfinite_cantera_window")
    summary = dict(
        sample_times_s=[p.time_s for p in window], max_sample_gap_s=max(gaps),
        net_amount_per_area=amounts, amount_unit="kmol_m^-2", integrated_flux_resolution_per_area=floors,
        net_status={k: ("unresolved" if abs(v) <= floors[k] else "net_production" if v > 0 else "net_consumption")
                    for k, v in amounts.items()},
    )

    if request.product_pair:
        end = window[-1].rates
        summary["pair_distribution"] = dict(
            scope="signed_net_exchange_within_specified_pair_only",
            instantaneous=dict(time_s=window[-1].time_s, **_pair_distribution(
                request.product_pair, end.gas_species_net_production, end.gas_flux_resolution, "kmol_m^-2_s^-1",
            )),
            cumulative=dict(start_s=window[0].time_s, end_s=window[-1].time_s, formula=request.formula,
                            **_pair_distribution(request.product_pair, amounts, floors, summary["amount_unit"])),
        )
    return summary


def _pair_plot(request, first, second=None):
    rows = [first] if second is None else [first, second]
    if second is not None and first["temperature_k"] == second["temperature_k"]:
        return dict(status="unavailable", reason="temperature_axis_requires_distinct_temperatures")
    context = {key: first[key] for key in (
        "mechanism", "mechanism_file_sha256", "pressure_pa", "feed_mole_fractions", "initial_coverages",
        "scope", "integration_error", "yield_unavailable",
    )}
    context.update(product_pair=request.product_pair, start_s=request.start_s, end_s=request.end_s,
                   formula=request.formula)
    datasets = []
    omitted = 0
    for i, name in enumerate(request.product_pair):
        for basis, field in (("instantaneous", "end_net_rate_per_area"), ("cumulative", "net_amount_per_area")):
            points, sources = [], {}
            for j, row in enumerate(rows):
                raw = row["pair_distribution"][basis]
                y = raw["molar_fractions"][name] if raw["molar_fractions"] else None
                omitted += y is None
                points.append(PlotPoint(point_id=str(j), x=row["temperature_k"], y=y))
                sources[str(j)] = dict(
                    **raw, numerator=row[field][name], temperature_k=row["temperature_k"],
                    prediction_sha256=row["prediction_sha256"], prediction_archive=row.get("prediction_archive"),
                    sample_times_s=row["sample_times_s"],
                )
            datasets.append(PlotDataset(
                dataset_id=f"{basis}-{i}", label=f"{name} {basis}", x_unit="K", y_unit="fraction", points=points,
                source=PlotSource(
                    engine="Cantera", output_origin="caller_supplied_prediction", point_sources=sources,
                    source_ref=dict(species=name, basis=basis), analysis_input_identity=dict(history_window=context),
                    data_note="Net molar shares within the named pair only. Not conversion or yield.",
                ),
            ))
    if omitted == 4 * len(rows):
        return dict(status="unavailable", omitted_points=omitted)
    identity = digest([context, [r["prediction_sha256"] for r in rows]])
    title = (f"Net molar shares: {' + '.join(request.product_pair)}"
             f"\nEnd at {request.end_s:g} s | Integrated over {request.start_s:g} to {request.end_s:g} s")
    if omitted:
        title += f" | {omitted} unavailable"
    plot = ScientificPlot(
        figure_id=f"pair-window-{identity[:16]}", title=title, kind="bar",
        x_axis=PlotAxis(label="Temperature", unit="K", tick_labels={r["temperature_k"]: str(r["temperature_k"]) for r in rows}),
        # Reserve space above the bars so the legend cannot obscure either near-unity fraction.
        y_axis=PlotAxis(label="Net molar share", unit="fraction", bounds=(0, 1.35),
                        tick_labels={i / 4: f"{i / 4:g}" for i in range(5)}),
        style=PlotStyle(legend_position="upper right", legend_font=PlotFont(size_pt=13)), datasets=datasets,
    )
    return dict(status="partial" if omitted else "ok", omitted_points=omitted,
                document=plot.model_dump(mode="json"), figure_identity=plot.identity())


def history_window(data: dict[str, Any], reader=None) -> dict[str, Any]:
    request = CanteraHistoryWindow.model_validate(data)
    names = request.species

    if request.plot_pair and not request.product_pair:
        raise ValueError("cantera_plot_requires_product_pair")
    if request.product_pair and (len(set(request.product_pair)) != 2 or not set(request.product_pair) <= set(names)):
        raise ValueError("choose_two_distinct_cantera_window_species")

    trials = []

    def evaluate(raw):
        options, source = bind_prediction(dict(prediction=raw), reader)
        prediction = options["prediction"]
        record, samples = _recorded_window(request, prediction)
        end = samples[-1].rates
        summary = _integrals(samples, request) | source | dict(
            prediction_sha256=digest(prediction), temperature_k=record.temperature_k,
            subsequent_steady_solve_excluded=record.endpoint_kind == "steady_solve",
            end_net_rate_per_area={k: end.gas_species_net_production[k] for k in names},
            end_rate_resolution={k: end.gas_flux_resolution[k] for k in names}, rate_unit="kmol_m^-2_s^-1",
        )
        if request.steady_plan:
            try:
                used = sum(row["status"] == "proposed" for row in trials)
                trial = _steady_trial(record, prediction, request.steady_plan, names, used)
            except (KeyError, ValueError, AttributeError):
                trial = dict(status="unavailable", reason="terminal_rates_residual_or_restart_inputs_missing_or_invalid")
            trials.append(dict(trial, temperature_k=record.temperature_k, prediction_sha256=summary["prediction_sha256"]))
        return record, samples, summary

    result, window, first = evaluate(request.prediction)
    feed = result.standard_state.gas_composition
    output = first | dict(
        type="cantera_history_window", status="ok", solver_invocations=0, formula=request.formula,
        scope="signed_net_interface_exchange_from_saved_transient_samples_only",
        integration_error="not_estimated; flux resolution is not quadrature accuracy",
        yield_unavailable="fixed_reservoirs_without_inlet_and_outlet_flows",
        pressure_pa=result.standard_state.gas_pressure_pa,
        feed_mole_fractions={k: v for k, v in feed.items() if v > 0}, initial_coverages=result.initial_coverages,
        mechanism=result.mechanism, mechanism_file_sha256=result.provenance.mechanism_file_sha256,
        scientific_qualification="not_assessed",
    )

    def finish():
        if plan := request.steady_plan:
            if len({row["temperature_k"] for row in trials}) != len(trials):
                raise ValueError("steady_plan_requires_distinct_temperatures")
            proposed = sum(row["status"] == "proposed" for row in trials)
            output["steady_plan"] = dict(
                **plan.model_dump(), rows=trials, proposed_solves=proposed,
                proposed_total_time_s=proposed * plan.next_time_s, submitted=False,
                scope="last_two_saved_samples_not_unique_steady_state; restart_from_initial_not_checkpoint",
            )
        return output

    if request.compare_prediction is None:
        if request.plot_pair:
            output["pair_plot"] = _pair_plot(request, output)
        return finish()

    other, other_window, second = evaluate(request.compare_prediction)
    for key in ("mechanism", "provenance", "cantera_version", "gas_phase", "surface_phase",
                "standard_state", "initial_coverages"):
        if getattr(other, key) != getattr(result, key):
            raise ValueError(f"cantera_window_mismatch_{key}")
    common = set(first["sample_times_s"]).intersection(second["sample_times_s"])
    a, b = [_integrals([p for p in rows if p.time_s in common], request) for rows in (window, other_window)]
    changed = len(common) < max(len(window), len(other_window))

    def direction(left, right, name):
        delta = right["net_amount_per_area"][name] - left["net_amount_per_area"][name]
        floor = sum(x["integrated_flux_resolution_per_area"][name] for x in (left, right))
        return (delta > floor) - (delta < -floor)

    reversed_order = {}
    for name in names:
        full, subset = direction(first, second, name), direction(a, b, name)
        reversed_order[name] = full != subset if changed and full and subset else None
    output["sampling_check"] = dict(
        second=second, first_common=a, second_common=b, subsampled=changed,
        net_amount_order_reversed=reversed_order,
        scope="exact_common_samples_only_not_convergence_or_matched_conversion",
    )
    if request.plot_pair:
        output["pair_plot"] = _pair_plot(request, output, second)
    return finish()


def _point(row, name, steady, reference_rates):
    if isinstance(row, _Failure):
        return None, dict(status="failed", reason=row.reason)
    rates = row if name in row.gas_species_net_production else row.feed or reference_rates
    if rates is None or name not in rates.gas_species_net_production or name not in rates.gas_flux_resolution:
        return None, dict(status="not_recorded", reason="feed_rate_not_recorded", plotted=False)
    value = rates.gas_species_net_production[name]
    floor = rates.gas_flux_resolution[name]
    expected = "unresolved" if abs(value) <= floor else "net_production" if value > 0 else "net_consumption"
    status = row.gas_flux_status.get(name, expected)
    check = row.steady
    passed = max(check.residual_resolution_s_inv, check.residual_s_inv) <= check.tolerance_s_inv
    if status != expected or check.requested != steady or passed != (check.status == "within_tolerance"):
        raise ValueError("inconsistent_cantera_flux_or_steady_status")
    visible = status != "unresolved" and (not steady or passed)
    return value if visible else None, dict(
        status="evaluated", raw_rate=value, gas_flux_resolution=floor, gas_flux_status=status,
        steady=check.model_dump(), plotted=visible,
    )


def _check_shares(row, products):
    # Check against the solver's own rule. Never invent a missing share or
    # silently turn a displayed subset into a different denominator.
    from .cantera_kinetics import _selectivity

    if isinstance(row, _Failure) or row.selectivity is None:
        return
    expected = _selectivity(products, row.gas_species_net_production, row.gas_flux_resolution)
    if (not expected or expected.keys() != row.selectivity.keys()
            or any(not math.isclose(row.selectivity[k], v, rel_tol=1e-12) for k, v in expected.items())):
        raise ValueError("inconsistent_cantera_recorded_selectivity")


def _carbon_split(row: _Endpoint, counts: dict[str, float]) -> tuple[dict[str, float] | None, float, list[str]]:
    from .cantera_kinetics import _selectivity

    rates = {k: row.gas_species_net_production[k] * n for k, n in counts.items()}
    floors = {k: row.gas_flux_resolution[k] * n for k, n in counts.items()}
    consumed = sorted(k for k in rates if rates[k] < -floors[k])
    return _selectivity(counts, rates, floors), math.fsum(rates.values()), consumed


def checked_comparison(prediction):
    result = _Prediction.model_validate(prediction)
    grid = result.temperature_comparison
    rows = grid.conditions
    first = rows[0]
    if (not isinstance(first, _Endpoint)
            or not first.temperature_k == result.temperature_k == grid.reference_temperature_k
            or result.endpoint_kind != grid.endpoint_kind
            or result.units.get("temperature") != "K"
            or result.units.get("gas_net_interface_production") != grid.rate_units
            or result.units.get("gas_flux_resolution") != grid.rate_units
            or len({row.temperature_k for row in rows}) != len(rows)
            or sum(isinstance(row, _Failure) for row in rows) != grid.failed):
        raise ValueError("inconsistent_cantera_temperature_comparison")
    # Older comparisons only retain the reference history and a common
    # horizon. Do not present that as independent timing evidence per row.
    timed = [row.transient_horizon_s for row in rows if isinstance(row, _Endpoint)]
    legacy = all(t is None for t in timed)
    if (result.history[-1].time_s != grid.transient_horizon_s
            or (not legacy and any(t != grid.transient_horizon_s for t in timed))):
        raise ValueError("inconsistent_cantera_transient_horizon")
    hashes = result.provenance.mechanism_file_sha256
    if result.mechanism not in hashes:
        raise ValueError("cantera_mechanism_digest_required")
    from .cantera_kinetics import surface_source_digest

    surface_id = surface_source_digest(prediction)
    # Historical receipts declare the surface once, without per-isotherm evidence.
    pinned = first.surface_source_sha256 is not None
    consistent = True
    recorded = first.gas_species_net_production.keys()
    composition = result.standard_state.gas_composition
    feed = {k: v for k, v in composition.items() if v > 0}
    extras = feed.keys() - recorded
    for row in rows:
        if isinstance(row, _Failure):
            continue
        if not (
            row.gas_species_net_production.keys() == row.gas_flux_resolution.keys()
            == row.gas_flux_status.keys() == recorded
        ):
            raise ValueError("inconsistent_cantera_species_across_temperatures")
        if row.surface_source_sha256 != (surface_id if pinned else None):
            consistent = False
        inlet = row.feed
        if (inlet is None) != (first.feed is None):
            raise ValueError("inconsistent_cantera_fixed_feed")
        if inlet is not None and (
            inlet.pressure_pa != result.standard_state.gas_pressure_pa
            or inlet.mole_fractions.keys() != feed.keys()
            or any(not math.isclose(inlet.mole_fractions[k], v, rel_tol=1e-12) for k, v in feed.items())
            or inlet.gas_species_net_production.keys() != extras
            or inlet.gas_flux_resolution.keys() != extras
        ):
            raise ValueError("inconsistent_cantera_fixed_feed")
    return result, first, surface_id if consistent else None, feed, legacy


def rate_plot(data, *, prediction_archive=None):
    request = CanteraRatePlot.model_validate(data)
    if isinstance(request.prediction, dict) and request.prediction.get("type") == "cantera_gas_instantaneous":
        if request.metric != "net_rate" or request.species not in (None, [request.prediction.get("target_species")]):
            raise ValueError("expected_recorded_cantera_gas_target_net_rate")
        return _gas_plot(request.prediction, prediction_archive)
    result, first, surface_id, feed, legacy = checked_comparison(request.prediction)
    if not surface_id:
        raise ValueError("inconsistent_cantera_mechanism_or_initial_coverages")
    grid = result.temperature_comparison
    rows = grid.conditions
    hashes = result.provenance.mechanism_file_sha256
    pinned = first.surface_source_sha256 is not None
    recorded = first.gas_species_net_production.keys()
    composition = result.standard_state.gas_composition
    carbon = request.metric == "carbon_share"
    shares = request.metric != "net_rate"
    products = list(recorded)
    if carbon:
        counts = result.product_carbon_atoms
        if counts is None or counts.keys() != recorded or not pinned:
            raise ValueError("cantera_carbon_share_requires_recorded_product_carbon_atoms")
        checksum = digest([surface_id, counts])
        if any(row.carbon_source_sha256 != checksum for row in rows if isinstance(row, _Endpoint)):
            raise ValueError("inconsistent_cantera_product_carbon_atoms")
        products = [k for k in recorded if counts[k] > 0]
        if len(products) < 2:
            raise ValueError("cantera_carbon_share_requires_two_listed_carbon_products")
        splits = {row.temperature_k: _carbon_split(row, counts) for row in rows if isinstance(row, _Endpoint)}
    names = request.species or products
    available = set(products) if shares else recorded | feed.keys()
    if len(set(names)) != len(names) or not set(names) <= available:
        raise ValueError("select_distinct_recorded_cantera_gas_species")
    steady = grid.endpoint_kind == "steady_solve"
    context = dict(
        mechanism=result.mechanism, mechanism_file_sha256=hashes, cantera_version=result.cantera_version,
        gas_phase=result.gas_phase, surface_phase=result.surface_phase, standard_state=result.standard_state.model_dump(),
        initial_coverages=result.initial_coverages, surface_source_sha256=surface_id,
        surface_evidence="each_evaluated_row" if pinned else "prediction_only",
        feed_evidence="reference_only" if first.feed is None else "each_evaluated_row",
        horizon_evidence="reference_history_only" if legacy else "reference_history_and_each_evaluated_row",
        **grid.model_dump(exclude={"conditions"}),
    )
    if carbon:
        context.update(product_carbon_atoms=counts, carbon_rate_units="kmol_C_m^-2_s^-1")
    if shares:
        if result.selectivity_basis != "molar_net_interface_gas_production":
            raise ValueError("cantera_recorded_molar_selectivity_basis_required")
        for row in rows:
            _check_shares(row, recorded)
        context.update(selectivity_basis=_CARBON if carbon else result.selectivity_basis, denominator_species=sorted(products),
                       element_balance_error_unit=result.units.get("element_balance_error"))
    identity = digest(request.prediction)
    datasets = []
    omitted = 0
    unit = "fraction" if shares else grid.rate_units.replace("_", " ")
    markers = ("circle", "square", "triangle", "diamond", "cross")
    for i, name in enumerate(names):
        points, sources = [], {}
        for j, row in enumerate(rows):
            value, source = _point(row, name, steady, result.rates if j == 0 else None)
            source["feed_mole_fraction"] = composition.get(name)
            if shares and isinstance(row, _Endpoint):
                if carbon:
                    split, total, consumed = splits[row.temperature_k]
                    fraction = split[name] if split else None
                    source.update(listed_carbon_rate_sum=total, consumed_carbon_products=consumed)
                    if consumed:
                        source["reason"] = "listed_carbon_product_net_consumption"
                    elif split is None:
                        source["reason"] = "nonpositive_or_unresolved_carbon_basis"
                    elif value is None:
                        source["reason"] = ("unresolved_product_flux" if source["gas_flux_status"] == "unresolved"
                                            else "requested_steady_state_unresolved")
                else:
                    fraction = row.selectivity[name] if row.selectivity else None
                    rates = row.gas_species_net_production
                    source.update(
                        recorded_share=fraction, listed_net_rate_sum=math.fsum(rates.values()),
                        consumed_products=sorted(k for k in rates if rates[k] < -row.gas_flux_resolution[k]),
                    )
                if len(recorded) < 2:
                    source["reason"] = "competing_products_not_recorded"
                elif fraction is None and not carbon:
                    source["reason"] = ("listed_product_net_consumption" if source["consumed_products"]
                                        else "no_recorded_selectivity")
                value = fraction if value is not None and "reason" not in source else None
                if carbon:
                    # Derived, not an independent recorded observation: keep the same gaps as the plot.
                    source["carbon_share"] = value
                source.update(
                    plotted=value is not None,
                    element_balance_error=row.element_balance_error,
                )
            omitted += value is None
            points.append(PlotPoint(point_id=str(j), x=row.temperature_k, y=value))
            sources[str(j)] = dict(temperature_k=row.temperature_k, **source)
        datasets.append(PlotDataset(
            dataset_id=f"gas-{i}", label=name, x_unit="K", y_unit=unit, points=points,
            style=PlotSeriesStyle(marker=markers[i % len(markers)]),
            source=PlotSource(
                engine=result.engine, output_origin="caller_supplied_prediction",
                source_ref=dict(species=name, prediction_sha256=identity,
                                series_sha256=digest([identity, name, context, sources])),
                analysis_input_identity=dict(isotherms=context), point_sources=sources,
                data_note=(
                    "Carbon share of listed net gas products, not feed conversion or yield." if carbon else
                    "Recorded molar share of listed net gas products, not conversion or yield." if shares else
                    "Independent isotherms. Missing markers: failed or unresolved. Negative: consumption."
                ),
            ),
        ))
    endpoint = "Steady solve" if steady else f"Transient at {grid.transient_horizon_s:g} s"
    title = f"{result.mechanism.rsplit('/', 1)[-1]} | {endpoint} | Surface {surface_id[:10]}"
    if omitted:
        title += f" | {omitted} missing or unresolved"
    feed_label = ", ".join(f"{k} {v:.4g}" for k, v in sorted(feed.items()))
    if len(feed_label) > 47:
        feed_label = "composition " + digest(feed)[:12] + " (see data)"
    title += f"\nFeed (mol/mol): {feed_label} | {result.standard_state.gas_pressure_pa:g} Pa"
    label = "Net gas rate"
    if shares:
        basis = " + ".join(sorted(products))
        kind = "carbon" if carbon else "molar"
        label = f"Net {kind} share: {basis}" if len(basis) <= 14 else f"Listed product {kind} share"
        # A filtered figure can show the same species under very different
        # denominators. Keep the basis visible even without the source JSON.
        if len(basis) > 14:
            if len(basis) > 48:
                basis = f"{len(products)} species | {digest(sorted(products))[:12]} (see CSV)"
            title += f"\nNet {kind} denominator: {basis}"
    plot = ScientificPlot(
        figure_id=f"cantera-{identity[:16]}" + ("-carbon" if carbon else "-shares" if shares else ""), title=title, kind="scatter",
        x_axis=PlotAxis(label="Temperature", unit="K"),
        y_axis=PlotAxis(label=label, unit=unit), datasets=datasets,
    )
    status = "unavailable" if omitted == len(names) * len(rows) else "partial" if omitted else "ok"
    return dict(
        type="cantera_rate_plot", status=status, omitted_points=omitted, solver_invocations=0,
        document=plot.model_dump(mode="json"), figure_identity=plot.identity(),
        scientific_qualification="not_assessed",
        **(dict(selectivity_basis=context["selectivity_basis"], denominator_species=sorted(products),
                conversion_unavailable="fixed_reservoirs_without_inlet_and_outlet_flows") if shares else {}),
    )


def _pair_rows(document: ScientificPlot):
    """Check both partners against the saved window, never infer the basis from editable labels."""
    context = document.datasets[0].source.analysis_input_identity["history_window"]
    pair = context["product_pair"]
    if (len(set(pair)) != 2 or len(pair) != 2 or len(document.datasets) != 4
            or document.x_axis.unit != "K" or document.y_axis.unit != "fraction"):
        raise ValueError("expected_cantera_pair_window")
    expected = {f"{basis}-{i}": dict(basis=basis, species=name)
                for i, name in enumerate(pair) for basis in ("instantaneous", "cumulative")}
    n = len(document.datasets[0].points)
    ids = [str(i) for i in range(n)]
    if n not in (1, 2):
        raise ValueError("expected_cantera_pair_window")
    groups, origins = {}, {}
    for series in document.datasets:
        src = series.source
        style = series.style
        if (src.engine != "Cantera" or src.source_ref != expected.pop(series.dataset_id)
                or src.analysis_input_identity["history_window"] != context
                or (series.x_unit, series.y_unit) != ("K", "fraction")
                or (style.x_scale, style.y_scale, style.x_offset, style.y_offset) != (1, 1, 0, 0)
                or sorted(src.point_sources) != ids or sorted(p.point_id for p in series.points) != ids):
            raise ValueError("inconsistent_cantera_pair_source")
        name, basis = src.source_ref["species"], src.source_ref["basis"]
        for point in series.points:
            key = point.point_id
            raw = dict(src.point_sources[key])
            value = raw.pop("numerator")
            origin = {k: raw.pop(k) for k in ("temperature_k", "prediction_sha256", "prediction_archive", "sample_times_s")}
            times = origin["sample_times_s"]
            info, values = groups.setdefault((key, basis), (raw, {}))
            if (point.x != origin["temperature_k"] or origins.setdefault(key, origin) != origin
                    or not times or times[0] != context["start_s"] or times[-1] != context["end_s"]
                    or any(a >= b for a, b in pairwise(times)) or info != raw
                    or raw["denominator_species"] != pair or not math.isfinite(value)
                    or point.y != (None if raw["unavailable"] else raw["molar_fractions"][name])):
                raise ValueError("inconsistent_cantera_pair_point")
            values[name] = value
    identity = digest([context, [origins[i]["prediction_sha256"] for i in ids]])
    if document.figure_id != f"pair-window-{identity[:16]}":
        raise ValueError("inconsistent_cantera_pair_identity")
    rows = []
    figure = document.identity()
    for (key, basis), (raw, values) in groups.items():
        end = basis == "instantaneous"
        unit = "kmol_m^-2_s^-1" if end else "kmol_m^-2"
        total = math.fsum(values.values())
        missing = raw["unavailable"]
        if (raw["denominator_unit"] != unit or raw["denominator"] != total
                or (end and raw["time_s"] != context["end_s"])
                or (not end and any(raw[k] != context[k] for k in ("start_s", "end_s", "formula")))
                or not missing.keys() <= values.keys()
                or any(v not in ("unresolved", "net_consumption") for v in missing.values())
                or any((v <= 0 and k not in missing) or (v >= 0 and missing.get(k) == "net_consumption")
                       for k, v in values.items())
                or raw["molar_fractions"] != (None if missing else {k: v / total for k, v in values.items()})):
            raise ValueError("inconsistent_cantera_pair_distribution")
        for name in pair:
            rows.append(dict(
                species=name, basis=basis, numerator=values[name], numerator_unit=unit,
                denominator_species=pair, denominator=total, denominator_unit=unit,
                plotted_value=None if missing else raw["molar_fractions"][name], plotted_unit="fraction",
                unavailable=missing, time_s=raw.get("time_s") if end else None,
                **origins[key], **context, figure_identity=figure,
            ))
    return rows


def rate_csv(document: ScientificPlot) -> str:
    """Export recorded points, not a refit or a rescaled presentation of rates."""
    from .kinetic_sweep_artifact import _cell

    if not document.datasets or not all(series.points for series in document.datasets):
        raise ValueError("expected_cantera_temperature_comparison")
    if document.figure_id.startswith("cantera-gas-"):
        try:
            rows = _gas_csv_rows(document)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("inconsistent_cantera_gas_source") from exc
    elif document.figure_id.startswith("pair-window-"):
        try:
            rows = _pair_rows(document)
        except (KeyError, TypeError, AttributeError, ArithmeticError) as exc:
            raise ValueError("inconsistent_cantera_pair_source") from exc
    else:
        rows = _rate_rows(document)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({key: _cell(value) for key, value in row.items()} for row in rows)
    return output.getvalue()


def _rate_rows(document: ScientificPlot):
    first = document.datasets[0].source
    context = first.analysis_input_identity["isotherms"]
    prediction = first.source_ref["prediction_sha256"]
    shares = "denominator_species" in context
    carbon = context.get("selectivity_basis") == _CARBON
    unit = "fraction" if shares else "kmol m^-2 s^-1"
    state = _StandardState.model_validate(context["standard_state"])
    if (document.figure_id != f"cantera-{prediction[:16]}" + ("-carbon" if carbon else "-shares" if shares else "")
            or context["rate_units"] != "kmol_m^-2_s^-1"
            or document.x_axis.unit != "K" or document.y_axis.unit != unit):
        raise ValueError("expected_cantera_temperature_comparison")
    common = dict(
        endpoint_kind=context["endpoint_kind"], transient_horizon_s=context["transient_horizon_s"],
        observation_time_s=context["transient_horizon_s"] if context["endpoint_kind"] == "transient" else None,
        horizon_evidence=context["horizon_evidence"], sampling=context["sampling"],
        pressure_pa=state.gas_pressure_pa, feed_mole_fractions={k: v for k, v in state.gas_composition.items() if v},
        feed_evidence=context["feed_evidence"], initial_coverages=context["initial_coverages"],
        surface_source_sha256=context.get("surface_source_sha256"),
        surface_evidence=context.get("surface_evidence", "prediction_only"),
        rate_units=context["rate_units"], selectivity_basis=context.get("selectivity_basis"),
        denominator_species=context.get("denominator_species"), mechanism=context["mechanism"],
        mechanism_file_sha256=context["mechanism_file_sha256"], cantera_version=context["cantera_version"],
        prediction_sha256=prediction, figure_identity=document.identity(),
    )
    if shares:
        common["denominator_species_sha256"] = digest(context["denominator_species"])
    if carbon:
        common.update(product_carbon_atoms=context["product_carbon_atoms"], carbon_rate_units=context["carbon_rate_units"])
    rows = []
    for dataset in document.datasets:
        source = dataset.source
        name = source.source_ref["species"]
        points = source.point_sources
        # Earlier plots retain the prediction digest and per-point source, but no series digest.
        checksum = source.source_ref.get("series_sha256")
        if (source.engine != "Cantera" or source.source_ref["prediction_sha256"] != prediction
                or source.analysis_input_identity["isotherms"] != context
                or (carbon and checksum is None)
                or (checksum is not None and checksum != digest([prediction, name, context, points]))
                or (dataset.style.x_scale, dataset.style.y_scale, dataset.style.x_offset, dataset.style.y_offset)
                != (1, 1, 0, 0)
                or points.keys() != {p.point_id for p in dataset.points}):
            raise ValueError("inconsistent_cantera_plot_source")
        for point in dataset.points:
            if point.point_id is None:
                raise ValueError("missing_cantera_plot_point_id")
            raw = points[point.point_id]
            field = "carbon_share" if carbon else "recorded_share" if shares else "raw_rate"
            expected = raw[field] if raw.get("plotted") else None
            if point.x != raw["temperature_k"] or point.y != expected:
                raise ValueError("inconsistent_cantera_plot_point")
            rows.append(dict(
                species=name, temperature_k=point.x, plotted_value=point.y, plotted_unit=unit,
                raw_rate=raw.get("raw_rate"), gas_flux_resolution=raw.get("gas_flux_resolution"),
                gas_flux_status=raw.get("gas_flux_status"), recorded_share=raw.get("recorded_share"),
                listed_net_rate_sum=raw.get("listed_net_rate_sum"), status=raw["status"],
                reason=raw.get("reason"), steady=raw.get("steady"), **common,
                **(dict(carbon_share=point.y, listed_carbon_rate_sum=raw.get("listed_carbon_rate_sum"),
                        consumed_carbon_products=raw.get("consumed_carbon_products"))
                   if carbon else dict(consumed_products=raw.get("consumed_products")) if shares else {}),
            ))
    return rows


class _GasRates(_Recorded):
    production: Annotated[float, Field(ge=0)]
    consumption: Annotated[float, Field(ge=0)]
    net: float


class _GasStep(_GasRates):
    reaction_index: Annotated[int, Field(ge=0)]
    equation: Name
    target_net_stoich: float
    forward_rop: Annotated[float, Field(ge=0)]
    reverse_rop: Annotated[float, Field(ge=0)]


class _GasPoint(_GasRates):
    temperature_k: Annotated[float, Field(gt=0)]
    native_net: float
    within_thermo_range: bool
    roundoff_allowance: Annotated[float, Field(ge=0)]
    omitted_count: Annotated[int, Field(ge=0)]
    contributions: list[_GasStep]


def _gas_net_change(low, high, before, after):
    """Only a retained pair supports a signed change; omitted steps may cancel."""
    steps = [dict(reaction_index=i, equation=before[i].equation,
                  delta_net=after[i].net - before[i].net)
             for i in sorted(before.keys() & after.keys())]
    steps.sort(key=lambda step: abs(step["delta_net"]), reverse=True)
    total = high.net - low.net
    paired = math.fsum(step["delta_net"] for step in steps)
    residual = total - paired
    unpaired = sorted(before.keys() ^ after.keys())
    tolerance = low.roundoff_allowance + high.roundoff_allowance
    closure = "incomplete"
    if not (unpaired or low.omitted_count or high.omitted_count):
        closure = "closed" if abs(residual) <= tolerance else "inconsistent"
    return dict(from_k=low.temperature_k, to_k=high.temperature_k, units="kmol_m^-3_s^-1",
                delta_total=total, delta_paired=paired, unattributed_net_change=residual,
                paired_steps=steps, unpaired_indices=unpaired,
                omitted_counts=[low.omitted_count, high.omitted_count],
                roundoff_allowance=tolerance, closure=closure)


def _gas_plot(prediction, prediction_archive):
    """Align one feed receipt by reaction index, never by rank or equation text."""
    from chem_compute_core.scientific_plot_render import SERIES_PALETTE

    from .cantera_flux import CanteraGasInput

    feed = CanteraGasInput.model_validate({k: prediction.get(k) for k in CanteraGasInput.model_fields})
    conditions = [_GasPoint.model_validate(item) for item in prediction.get("conditions", [])]
    if (prediction.get("units") != "kmol_m^-3_s^-1"
            or prediction.get("basis") != "independent_feed_TPX_not_steady_yield_or_rate_control"
            or not all(prediction.get(k) for k in ("mechanism_sha256", "cantera_version", "phase"))
            or abs(math.fsum(feed.gas_mole_fractions.values()) - 1) > 1e-10
            or [row.temperature_k for row in conditions] != feed.temperatures_k
            or len(set(feed.temperatures_k)) != len(conditions)):
        raise ValueError("inconsistent_cantera_gas_feed_record")
    # The temperature-sorted point ID and reaction index are not archive row offsets.
    positions = {row.temperature_k: (i, {step.reaction_index: j for j, step in enumerate(row.contributions)})
                 for i, row in enumerate(conditions)}
    conditions.sort(key=lambda r: r.temperature_k)
    labels, records = {}, []
    for row in conditions:
        lookup = {}
        tol = row.roundoff_allowance
        if abs(row.net - row.native_net) > tol or abs(row.production - row.consumption - row.net) > tol:
            raise ValueError("inconsistent_cantera_gas_totals")
        for part in row.contributions:
            i, nu = part.reaction_index, part.target_net_stoich
            key = part.equation, nu
            if i in lookup or labels.setdefault(i, key) != key or not nu:
                raise ValueError("inconsistent_cantera_gas_reaction_index")
            f, r = nu * part.forward_rop, -nu * part.reverse_rop
            if (abs(part.production - max(f, r)) > tol or abs(part.consumption + min(f, r)) > tol
                    or abs(part.net - part.production + part.consumption) > tol):
                raise ValueError("inconsistent_cantera_gas_direction")
            lookup[i] = part
        for key in ("production", "consumption"):
            delta = getattr(row, key) - math.fsum(getattr(part, key) for part in lookup.values())
            if delta < -tol or (row.omitted_count == 0 and delta > tol):
                raise ValueError("inconsistent_cantera_gas_totals")
        records.append(lookup)
    context = {k: prediction[k] for k in (*CanteraGasInput.model_fields, "mechanism_sha256", "phase",
                                         "cantera_version", "units", "basis")}
    if prediction_archive:
        # Keep the explicit file binding inside the figure digest. Export never opens the source.
        context.update(prediction_archive=prediction_archive, archive_scope="historical_snapshot_not_rechecked")
    identity = digest(prediction)
    datasets, reversals = [], []
    omitted = 0
    unit = "kmol m⁻³ s⁻¹"
    for index in [None, *sorted(labels)]:
        points, sources = [], {}
        previous = None
        for j, (row, lookup) in enumerate(zip(conditions, records, strict=True)):
            part = row if index is None else lookup.get(index)
            y = part.net if part else None
            omitted += y is None
            points.append(PlotPoint(point_id=str(j), x=row.temperature_k, y=y))
            source = row.model_dump(exclude={"contributions", "production", "consumption", "net", "native_net"})
            source.update(production=None, consumption=None, net=None, direction="not_retained")
            if prediction_archive:
                condition, offsets = positions[row.temperature_k]
                source.update(condition_index=condition, contribution_index=offsets.get(index))
            if index is not None:
                source.update(reaction_index=index, equation=labels[index][0], target_net_stoich=labels[index][1])
            if part:
                source.update(part.model_dump(exclude={"contributions"}))
                direction = ("unresolved" if abs(y) <= row.roundoff_allowance else "source" if y > 0 else "sink")
                source["direction"] = direction
                if (index is not None and previous in ("source", "sink")
                        and direction in ("source", "sink") and previous != direction):
                    reversals.append(dict(reaction_index=index, equation=part.equation,
                                          from_k=points[-2].x, to_k=row.temperature_k, before=previous, after=direction))
            sources[str(j)] = source
            previous = source["direction"]
        name = "total" if index is None else f"R{index}"
        # Reserve the large open diamond for the total, even where points coincide.
        cycle = len(datasets) // len(SERIES_PALETTE)
        marker = "diamond" if index is None else ("circle", "square", "triangle")[cycle % 3]
        datasets.append(PlotDataset(
            dataset_id=name, label=name, x_unit="K", y_unit=unit, points=points,
            style=PlotSeriesStyle(marker=marker, marker_size_pt=12 if index is None else 8),
            source=PlotSource(engine="Cantera", output_origin="caller_supplied_prediction",
                              source_ref=dict(prediction_sha256=identity),
                              analysis_input_identity=dict(gas_feed=context), point_sources=sources,
                              data_note="Zero-based step indices. Missing is not zero. Total includes omitted steps.")))
    # The union of two top-ten lists already clips the standard 22 pt legend.
    style = PlotStyle(legend_position="center" if len(conditions) == 2 else "best")
    page = style.page
    height_pt = (page.height_mm - page.top_mm - page.bottom_mm) * 72 / 25.4
    style.legend_font.size_pt = min(style.legend_font.size_pt, height_pt / (1.6 * len(datasets) + 2))
    plot = ScientificPlot(
        style=style,
        figure_id="cantera-gas-" + digest([identity, context, {s.dataset_id: s.source.point_sources for s in datasets}])[:16],
        title=f"{feed.mechanism} | {feed.target_species} | initial feed at {feed.pressure_pa:g} Pa",
        kind="scatter", x_axis=PlotAxis(label="Temperature", unit="K"),
        y_axis=PlotAxis(label="Net gas source", unit=unit), datasets=datasets)
    return dict(type="cantera_rate_plot", status="partial" if omitted or any(r.omitted_count for r in conditions) else "ok",
                solver_invocations=0, scientific_qualification="not_assessed", omitted_points=omitted,
                net_changes=[_gas_net_change(lo, hi, a, b)
                             for (lo, hi), (a, b) in zip(pairwise(conditions), pairwise(records), strict=True)],
                reversals=reversals, reversal_scope="resolved_steps_recorded_at_adjacent_sorted_temperatures_only",
                document=plot.model_dump(mode="json"), figure_identity=plot.identity())


def _gas_csv_rows(document):
    first = document.datasets[0].source
    context = first.analysis_input_identity["gas_feed"]
    identity = first.source_ref["prediction_sha256"]
    sources = {s.dataset_id: s.source.point_sources for s in document.datasets}
    unit = document.y_axis.unit
    if unit not in ("kmol m^-3 s^-1", "kmol m⁻³ s⁻¹"):
        raise ValueError("inconsistent_cantera_gas_source")
    if (document.figure_id != "cantera-gas-" + digest([identity, context, sources])[:16]
            or document.x_axis.unit != "K" or context["units"] != "kmol_m^-3_s^-1"):
        raise ValueError("inconsistent_cantera_gas_source")
    rows = []
    for series in document.datasets:
        style = series.style
        source = series.source
        if (source.analysis_input_identity != first.analysis_input_identity or source.source_ref != first.source_ref
                or (series.x_unit, series.y_unit) != ("K", unit)
                or (style.x_scale, style.y_scale, style.x_offset, style.y_offset) != (1, 1, 0, 0)
                or sorted(p.point_id for p in series.points) != sorted(source.point_sources)):
            raise ValueError("inconsistent_cantera_gas_series")
        for point in series.points:
            data = source.point_sources[point.point_id]
            if (point.x, point.y) != (data["temperature_k"], data["net"]):
                raise ValueError("inconsistent_cantera_gas_point")
            rows.append(dict(context, prediction_sha256=identity, series=series.dataset_id,
                             reaction_index=None, equation=None, target_net_stoich=None, forward_rop=None, reverse_rop=None)
                        | data)
    return rows
