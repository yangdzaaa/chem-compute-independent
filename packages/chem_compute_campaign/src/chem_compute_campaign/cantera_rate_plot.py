"""Read a supplied Cantera temperature comparison without reloading its mechanism."""

from typing import Annotated, Literal

from chem_compute_core.scientific_plot import (
    PlotAxis,
    PlotDataset,
    PlotPoint,
    PlotSeriesStyle,
    PlotSource,
    ScientificPlot,
)
from pydantic import BaseModel, ConfigDict, Field

from .kinetic_handoff import Input, Name
from .kinetics_inference_forward import digest


class CanteraRatePlot(Input):
    prediction: dict = Field(description="Original cantera_surface required_followups[0] with temperature_comparison")
    species: list[Name] | None = Field(default=None, min_length=1, description="Default: all recorded gas rates")


class _Recorded(BaseModel):
    # Read only the fields needed for this projection, not a second solver input.
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class _Steady(_Recorded):
    requested: bool
    status: Literal["within_tolerance", "unresolved"]
    residual_s_inv: float = Field(ge=0)
    residual_resolution_s_inv: float = Field(ge=0)
    tolerance_s_inv: float = Field(gt=0)


class _Endpoint(_Recorded):
    status: Literal["evaluated"]
    temperature_k: float = Field(gt=0)
    steady: _Steady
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


class _Prediction(_Recorded):
    type: Literal["cantera_surface_transient"]
    kind: Literal["prediction"]
    engine: Literal["Cantera"]
    cantera_version: str
    mechanism: str
    gas_phase: str
    surface_phase: str
    temperature_k: float
    endpoint_kind: str
    temperature_comparison: _Comparison
    units: dict[str, str]
    provenance: _Provenance
    standard_state: dict


def _point(row, name, steady):
    if isinstance(row, _Failure):
        return None, dict(status="failed", reason=row.reason)
    value = row.gas_species_net_production[name]
    floor = row.gas_flux_resolution[name]
    status = row.gas_flux_status[name]
    expected = "unresolved" if abs(value) <= floor else "net_production" if value > 0 else "net_consumption"
    check = row.steady
    passed = max(check.residual_resolution_s_inv, check.residual_s_inv) <= check.tolerance_s_inv
    if status != expected or check.requested != steady or passed != (check.status == "within_tolerance"):
        raise ValueError("inconsistent_cantera_flux_or_steady_status")
    visible = status != "unresolved" and (not steady or passed)
    return value if visible else None, dict(
        status="evaluated", raw_rate=value, gas_flux_resolution=floor, gas_flux_status=status,
        steady=check.model_dump(), plotted=visible,
    )


def rate_plot(data):
    request = CanteraRatePlot.model_validate(data)
    result = _Prediction.model_validate(request.prediction)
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
    hashes = result.provenance.mechanism_file_sha256
    if result.mechanism not in hashes:
        raise ValueError("cantera_mechanism_digest_required")
    recorded = first.gas_species_net_production.keys()
    for row in rows:
        if isinstance(row, _Endpoint) and not (
            row.gas_species_net_production.keys() == row.gas_flux_resolution.keys()
            == row.gas_flux_status.keys() == recorded
        ):
            raise ValueError("inconsistent_cantera_species_across_temperatures")
    names = request.species or list(recorded)
    if len(set(names)) != len(names) or not set(names) <= recorded:
        raise ValueError("select_distinct_recorded_cantera_gas_species")
    steady = grid.endpoint_kind == "steady_solve"
    context = dict(
        mechanism=result.mechanism, mechanism_file_sha256=hashes, cantera_version=result.cantera_version,
        gas_phase=result.gas_phase, surface_phase=result.surface_phase, standard_state=result.standard_state,
        **grid.model_dump(exclude={"conditions"}),
    )
    identity = digest(request.prediction)
    datasets = []
    omitted = 0
    unit = grid.rate_units.replace("_", " ")
    markers = ("circle", "square", "triangle", "diamond", "cross")
    for i, name in enumerate(names):
        points, sources = [], {}
        for j, row in enumerate(rows):
            value, source = _point(row, name, steady)
            omitted += value is None
            points.append(PlotPoint(point_id=str(j), x=row.temperature_k, y=value))
            sources[str(j)] = dict(temperature_k=row.temperature_k, **source)
        datasets.append(PlotDataset(
            dataset_id=f"gas-{i}", label=name, x_unit="K", y_unit=unit, points=points,
            style=PlotSeriesStyle(marker=markers[i % len(markers)]),
            source=PlotSource(
                engine=result.engine, output_origin="caller_supplied_prediction",
                source_ref=dict(species=name, prediction_sha256=identity),
                analysis_input_identity=dict(isotherms=context), point_sources=sources,
                data_note="Independent isotherms. Missing markers: failed or unresolved. Negative: consumption.",
            ),
        ))
    endpoint = "Steady solve" if steady else f"Transient at {grid.transient_horizon_s:g} s"
    title = f"{result.mechanism.rsplit('/', 1)[-1]} | {endpoint}"
    if omitted:
        title += f" | {omitted} missing or unresolved"
    plot = ScientificPlot(
        figure_id=f"cantera-{identity[:16]}", title=title, kind="scatter",
        x_axis=PlotAxis(label="Temperature", unit="K"),
        y_axis=PlotAxis(label="Net gas rate", unit=unit), datasets=datasets,
    )
    status = "unavailable" if omitted == len(names) * len(rows) else "partial" if omitted else "ok"
    return dict(
        type="cantera_rate_plot", status=status, omitted_points=omitted, solver_invocations=0,
        document=plot.model_dump(mode="json"), figure_identity=plot.identity(),
        scientific_qualification="not_assessed",
    )
