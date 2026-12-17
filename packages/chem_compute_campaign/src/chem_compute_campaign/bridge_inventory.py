"""Audit supplied event-level evidence for one finite reservoir."""

import math
from typing import Annotated, Literal

from pydantic import Field

from .kinetic_handoff import Input, Name

Count = Annotated[int, Field(ge=0)]
Amount = Annotated[float, Field(ge=0)]
Positive = Annotated[float, Field(gt=0)]


class _Event(Input):
    index: Count
    time_s: Positive
    direction: Literal["consume", "release", "feed", "efflux"]
    before_count: Amount
    after_count: Amount
    rate_per_assignment_s_inv: Amount


class _InventoryTrace(Input):
    basis: Literal["closed_unit_exchange", "immigration_death_unit_exchange"]
    source_ref: Name
    evidence_kind: Literal["controlled", "producer_trace"]
    reservoir: Name
    amount_per_activity: Positive
    initial_count: Amount
    end_time_s: Positive
    final_count: Amount
    event_count: Count
    events_complete: bool
    consume_unit_activity_rate_s_inv: Positive
    release_rate_s_inv: Positive
    feed_rate_s_inv: Annotated[float, Field(ge=0)] = 0.0
    efflux_per_particle_s_inv: Annotated[float, Field(ge=0)] = 0.0
    events: list[_Event]


def audit_inventory_trace(request):
    if isinstance(request, dict) and request.keys() == {"schema"} and request["schema"] is True:
        return dict(
            status="ok", schema=_InventoryTrace.model_json_schema(), can_promote_to_success=False
        )
    if (
        isinstance(request, dict)
        and request.get("basis") == "externally_prescribed_MKM_film_activity"
    ):
        return dict(
            status="unknown",
            reason="prescribed_activity_contains_no_event_inventory",
            can_promote_to_success=False,
        )
    trace = _InventoryTrace.model_validate(request)
    if not trace.events_complete:
        return dict(
            status="unknown",
            reason="recorded_events_do_not_cover_the_window",
            can_promote_to_success=False,
        )
    if len(trace.events) != trace.event_count:
        raise ValueError("inventory_trace_missing_or_extra_events")
    time = 0.0
    count = float(trace.initial_count)
    minimum = count
    feed_count = efflux_count = reaction_change = 0
    for i, event in enumerate(trace.events):
        if event.index != i or not time <= event.time_s <= trace.end_time_s:
            raise ValueError("inventory_trace_event_order_or_time_mismatch")
        direction = event.direction
        if trace.basis == "closed_unit_exchange" and direction in {"feed", "efflux"}:
            raise ValueError("inventory_trace_open_event_in_closed_window")
        change = -1 if direction in {"consume", "efflux"} else 1
        after = count + change
        if (
            after < 0
            or not math.isclose(event.before_count, count, rel_tol=0, abs_tol=1e-10)
            or not math.isclose(event.after_count, after, rel_tol=0, abs_tol=1e-10)
        ):
            raise ValueError("inventory_trace_discontinuous_or_negative_inventory")
        rate = {
            "consume": trace.consume_unit_activity_rate_s_inv * (count / trace.amount_per_activity),
            "release": trace.release_rate_s_inv,
            "feed": trace.feed_rate_s_inv,
            "efflux": trace.efflux_per_particle_s_inv * count,
        }[direction]
        if not math.isclose(rate, event.rate_per_assignment_s_inv, rel_tol=1e-10, abs_tol=0):
            raise ValueError("inventory_trace_rate_inconsistent_with_pre_event_activity")
        if direction == "feed":
            feed_count += 1
        elif direction == "efflux":
            efflux_count += 1
        else:
            reaction_change += change
        count, time = after, event.time_s
        minimum = min(minimum, count)
    if not math.isclose(count, trace.final_count, rel_tol=0, abs_tol=1e-10):
        raise ValueError("inventory_trace_terminal_balance_mismatch")
    return dict(
        status="verified",
        basis=trace.basis,
        verification_scope="supplied_event_order_count_and_per_assignment_rate",
        evidence_kind=trace.evidence_kind,
        source_ref=trace.source_ref,
        reservoir=trace.reservoir,
        count_unit="particles_per_simulated_cell",
        event_count=trace.event_count,
        initial_count=trace.initial_count,
        final_count=count,
        minimum_count=minimum,
        net_event_change_count=count - trace.initial_count,
        balance_residual_count=count - trace.final_count,
        feed_count=feed_count,
        efflux_count=efflux_count,
        reaction_change=reaction_change,
        observation_window_s=[0.0, trace.end_time_s],
        scientific_qualification="not_evaluated",
        can_promote_to_success=False,
    )
