"""Integrated signed reservoir exchange over selected whole stages of one saved trajectory."""

import math
from typing import Any

from pydantic import Field

from .kinetic_handoff import Input, Name

Row = dict[str, Any]


class StageWindow(Input):
    first_stage: int = Field(ge=1)
    last_stage: int = Field(ge=1)


class ProtocolReview(Input):
    species: Name
    surface_species: Name | None = None
    windows: list[StageWindow] | None = Field(
        default=None, min_length=1, max_length=2,
        description="Inclusive, one-based stages; omit for the whole trajectory.",
    )
    include_plot: bool = False
    include_step_exchange: bool = Field(
        default=False, description="Resolve each window's signed exchange by TS from recorded net extents.",
    )


def step_exchange_available(protocol: Row) -> bool:
    pathway = protocol.get("reaction_pathway") or {}
    if pathway.get("basis") != "integrated_forward_minus_reverse_per_reference_site":
        return False
    steps = {step["ts"] for step in pathway.get("reference_steps", [])}
    return bool(steps) and all(
        steps <= segment["prediction"].get("extent_per_site", {}).keys() for segment in protocol["segments"]
    )


def _step_exchange(review: Row, protocol: Row, key: str) -> None:
    """Apply signed stoichiometry to the actual integrated extents, never to endpoint fluxes."""
    if not step_exchange_available(protocol):
        review["step_exchange_unavailable"] = "reaction_extents_not_recorded"
        return
    pathway = protocol["reaction_pathway"]
    coefficients = {}
    references = {}
    for step in pathway["reference_steps"]:
        coefficient = step["products"].get(key, 0) - step["reactants"].get(key, 0)
        if coefficient:
            coefficients[step["ts"]] = coefficient
            references[step["ts"]] = {k: step[k] for k in ("products", "reactants", "connectivity_evidence")}
    review.update(extent_basis=pathway["basis"], exchange_steps=references)
    for window in review["windows"]:
        segments = protocol["segments"][window["first_stage"] - 1:window["last_stage"]]
        exchange = {}
        for ts, nu in coefficients.items():
            extent = math.fsum(seg["prediction"]["extent_per_site"][ts] for seg in segments)
            exchange[ts] = dict(
                stoichiometric_coefficient=nu, extent_per_site=extent, net_yield_per_site=nu * extent,
                mean_rate_per_site_s=nu * extent / window["duration_s"],
            )
        window["step_exchange"] = exchange


def _stage(segment: Row, duration: float, index: int, pick: ProtocolReview) -> Row:
    pred = segment["prediction"]
    key = pick.species
    if key not in pred.get("yield_per_site", {}):
        raise ValueError("protocol_requires_recorded_reservoir_yield")
    exchange = pred["yield_per_site"][key]
    row: Row = dict(
        stage=index, start_s=segment["start_s"], end_s=segment["end_s"], duration_s=duration,
        net_yield_per_site=exchange, mean_rate_per_site_s=exchange / duration,
        endpoint_rate_per_site_s=pred.get("reservoir_production_per_site_s", {}).get(key),
        steady_window=pred.get("steady_window"), reservoir_activity=pred.get("reservoir_activities", {}).get(key),
    )
    if pick.surface_species:
        name = pick.surface_species
        if name not in pred.get("initial", {}) or name not in pred.get("coverage", {}):
            raise ValueError("protocol_requires_recorded_surface_amounts")
        row.update(initial_surface_amount=pred["initial"][name], final_surface_amount=pred["coverage"][name])
    control = segment.get("che") or segment.get("potential_response")
    if control:
        row.update(potential_v=control["potential_v"], potential_scale=control.get("convention", control)["potential_scale"])
        row.update({k: control[k] for k in (
            "ph", "reference_ref", "potential_reference_v", "reference_potential_v", "ph_reference", "convention",
        ) if k in control})
    if "reservoir" in segment:
        row["reservoir"] = segment["reservoir"]
    if film := pred.get("film_boundary", {}).get(key):
        row["film"] = dict(
            initial_inventory_per_site=film["initial_activity"] * film["amount_per_site_per_activity"],
            final_inventory_per_site=film["inventory_per_site"],
            integrated_bulk_influx_per_site=film["integrated_bulk_influx_per_site"],
        )
    return row


def _window(rows: list[Row]) -> Row:
    first, last = rows[0], rows[-1]
    total = math.fsum(row["net_yield_per_site"] for row in rows)
    duration = math.fsum(row["duration_s"] for row in rows)
    result: Row = dict(
        first_stage=first["stage"], last_stage=last["stage"], start_s=first["start_s"], end_s=last["end_s"],
        duration_s=duration, net_yield_per_site=total, mean_rate_per_site_s=total / duration,
    )
    if "initial_surface_amount" in first:
        result.update(initial_surface_amount=first["initial_surface_amount"],
                      final_surface_amount=last["final_surface_amount"],
                      surface_amount_change=last["final_surface_amount"] - first["initial_surface_amount"])
    if "film" in first:
        start = first["film"]["initial_inventory_per_site"]
        end = last["film"]["final_inventory_per_site"]
        influx = math.fsum(row["film"]["integrated_bulk_influx_per_site"] for row in rows)
        result["film"] = dict(
            initial_inventory_per_site=start, final_inventory_per_site=end,
            integrated_bulk_influx_per_site=influx, closure_error_per_site=math.fsum([end, -start, -influx, -total]),
        )
    return result


def _plot(review: Row, token: str, task_id: str) -> Row:
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSource,
        ScientificPlot,
    )

    # Disconnected interval means: no interpolated transient or jump at a switch.
    points: list[PlotPoint] = []
    sources = {}
    for row in review["stages"]:
        if points:
            points.append(PlotPoint(x=row["start_s"], y=None))
        name = str(row["stage"])
        rate = row["mean_rate_per_site_s"]
        points.extend([PlotPoint(point_id=name, x=row["start_s"], y=rate), PlotPoint(x=row["end_s"], y=rate)])
        sources[name] = row
    unit = "1/(reference site s)"
    source = PlotSource(
        source_ref=dict(snapshot_token=token, task_id=task_id, protocol_evidence=review["protocol_evidence"],
                        species=review["species"]),
        point_sources=sources, analysis_input_identity={"condition_context": review["condition_context"]},
        data_note="Whole-stage signed reaction exchange / duration, not instantaneous flux, bulk influx or current.",
    )
    if review.get("surface_species"):
        source.source_ref["surface_species"] = review["surface_species"]
    document = ScientificPlot(
        figure_id="protocol-stage-rates", title=f"Net exchange of {review['species']}",
        x_axis=PlotAxis(label="Elapsed time", unit="s"), y_axis=PlotAxis(label="Stage mean rate", unit=unit),
        datasets=[PlotDataset(dataset_id="means", label=review["species"], x_unit="s", y_unit=unit,
                              source=source, points=points)],
    )
    return dict(document=document.model_dump(mode="json"), figure_identity=document.identity())


def recorded_protocol(record: Row, pick: ProtocolReview, token: str) -> Row:
    result = record["result"]
    outputs = result.get("required_followups") or []
    if result.get("status") != "ok" or not outputs or outputs[0].get("type") != "open_potential_protocol":
        raise ValueError("expected_completed_open_potential_protocol")
    protocol = outputs[0]
    segments = protocol["segments"]
    item = record["item"]
    # Avoid subtracting close floating-point timestamps after a long stage.
    program = item["handoff"]["potential_protocol"]
    schedule = program["stages"]
    products = program.get("selectivity_products")
    if len(schedule) != len(segments) or protocol.get("normalization") != "per_reference_site":
        raise ValueError("protocol_stage_or_basis_mismatch")
    windows = pick.windows or [StageWindow(first_stage=1, last_stage=len(segments))]
    stages: dict[int, Row] = {}
    answers = []
    for window in windows:
        if not window.first_stage <= window.last_stage <= len(segments):
            raise ValueError("expected_inclusive_existing_protocol_stages")
        selected = []
        for index in range(window.first_stage, window.last_stage + 1):
            segment = segments[index - 1]
            duration = schedule[index - 1]["duration_s"]
            if duration <= 0 or segment["end_s"] != segment["start_s"] + duration:
                raise ValueError("protocol_stage_duration_mismatch")
            if index not in stages:
                stages[index] = _stage(segment, duration, index, pick)
            selected.append(stages[index])
        summary = _window(selected)
        if products:
            from .kinetic_conditions import integrated_product_selectivity

            predictions = [segments[row["stage"] - 1]["prediction"] for row in selected]
            yields = {name: math.fsum(p["yield_per_site"][name] for p in predictions) for name in products}
            floors = [p.get("flux_resolution_per_site_s", {}) for p in predictions]
            summary["product_net_yield_per_site"] = yields
            if all(set(products) <= floor.keys() for floor in floors):
                summary["selectivity"] = integrated_product_selectivity(
                    products, yields, summary["duration_s"], [row["duration_s"] for row in selected], floors,
                )
            else:
                summary["selectivity"] = dict(status="flux_resolution_not_recorded", values=None)
        answers.append(summary)
    review: Row = dict(
        species=pick.species, surface_species=pick.surface_species, basis="signed_net_reaction_exchange_per_reference_site",
        condition_context=protocol["condition_context"], protocol_evidence=protocol["protocol_evidence"],
        stages=[stages[k] for k in sorted(stages)], windows=answers,
        yield_unit="1/reference site", rate_unit="1/(reference site s)",
    )
    if len(answers) == 2:
        review["second_minus_first"] = {k: answers[1][k] - answers[0][k] for k in (
            "net_yield_per_site", "mean_rate_per_site_s", "final_surface_amount", "surface_amount_change",
        ) if k in answers[0]}
    if products:
        review.update(selectivity_products=products, selectivity_basis="window_net_molar_reservoir_production")
    if pick.include_step_exchange:
        _step_exchange(review, protocol, pick.species)
    if pick.include_plot:
        review["plot"] = _plot(review, token, item["task_id"])
    return review
