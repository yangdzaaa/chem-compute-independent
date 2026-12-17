"""Replay a sampled mean-field film activity as an external spatial protocol."""

from bisect import bisect_right
from typing import Annotated

from pydantic import Field

from .kinetic_conditions import PotentialResponse
from .kinetic_handoff import Input, Name
from .open_kinetics import resolved_open_network


class FilmReplay(Input):
    evidence: Name
    stage_end_times_s: list[Annotated[float, Field(gt=0)]] = Field(min_length=2, max_length=32)
    max_sampled_activity_error: Annotated[float, Field(gt=0)]
    potential_response: PotentialResponse
    require_inventory_feedback: bool = False


def bind_film_replay(prediction, request, context, mapping):
    cfg = FilmReplay.model_validate(request)
    film = prediction.get("film_boundary")
    if not film or prediction.get("lateral_interactions"):
        raise ValueError("spatial_film_replay_requires_film_without_mean_field_interactions")
    if cfg.require_inventory_feedback:
        raise ValueError("spatial_film_inventory_feedback_blocked_requires_event_coupled_solver")
    grid = cfg.potential_response
    if grid.potential_v != grid.reference_potential_v:
        raise ValueError("spatial_film_replay_requires_fixed_reference_potential")
    ends = cfg.stage_end_times_s
    if ends != sorted(set(ends)) or ends[-1] != prediction["time_s"]:
        raise ValueError("spatial_film_replay_stage_ends_must_cover_horizon")
    initial = {name: row["initial_activity"] for name, row in film.items()}
    samples = {
        0.0: initial,
        **{row["time_s"]: row["film_activities"] for row in prediction["history"]},
        prediction["time_s"]: {name: row["activity"] for name, row in film.items()},
    }
    if any(time not in samples for time in ends):
        raise ValueError("spatial_film_replay_requires_recorded_stage_boundaries")
    # Freeze the activity seen by spatial events during each stage. The first
    # stage uses the binding's reference activities, as required by the solver.
    starts = [0.0, *ends[:-1]]
    held = [samples[start] for start in starts]
    errors = dict.fromkeys(film, 0.0)
    for time, measured in samples.items():
        stage = max(0, bisect_right(starts, time) - 1)
        # Also compare the pre-switch approximation to each sampled boundary.
        used = (stage - 1, stage) if stage and time == starts[stage] else (stage,)
        for name in film:
            errors[name] = max(errors[name], *(abs(measured[name] - held[i][name]) for i in used))
    if any(error > cfg.max_sampled_activity_error for error in errors.values()):
        raise ValueError("spatial_film_replay_sampled_activity_error_exceeded")
    network = resolved_open_network({k: v for k, v in prediction.items() if k != "film_boundary"})
    for name, activity in initial.items():
        state = network["species"][name]
        state.pop("ideal_solution", None)
        state.update(activity=activity, pressure_bar=None, standard_pressure_bar=None)
    stages = [
        dict(
            end_time_s=end, potential_v=grid.potential_v, reservoir_activities=activity if i else {}
        )
        for i, (end, activity) in enumerate(zip(ends, held, strict=True))
    ]
    return (
        dict(
            context,
            document=network,
            source=mapping,
            potential_response=grid.model_dump(),
            potential_protocol=dict(stages=stages, evidence=cfg.evidence),
        ),
        dict(
            basis="externally_prescribed_MKM_film_activity",
            coupled_to_spatial_events=False,
            spatial_inventory=dict(
                status="unknown",
                reason="spatial_events_do_not_update_prescribed_film",
                amount_per_site=None,
                balance_error_per_site=None,
            ),
            approximation=dict(
                status="conditional_on_prescribed_activity",
                spatial_feedback_error_bound=None,
                applies_to="rates_and_events_given_the_recorded_activity_protocol",
            ),
            source=cfg.evidence,
            stage_end_times_s=ends,
            stage_start_activity=held,
            max_sampled_activity_error=errors,
            sampled_activity_error_tolerance=cfg.max_sampled_activity_error,
            continuous_interpolation_error="not_estimated",
            film_boundary=film,
        ),
    )
