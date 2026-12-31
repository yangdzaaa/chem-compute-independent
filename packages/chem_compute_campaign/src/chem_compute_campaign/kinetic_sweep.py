"""Bounded pages of independent mean-field conditions."""

import json
from hashlib import sha256
from typing import Literal

from pydantic import Field, model_validator

from .kinetic_conditions import (
    Conditions,
    PotentialResponse,
    ReservoirActivities,
    Review,
    validate_reservoir_targets,
    with_reservoir_activities,
)
from .kinetic_handoff import Input, Name
from .open_kinetics import OpenNetwork, Positive


class TemperatureCase(Input):
    temperature_k: Positive
    species_g_ev: dict[Name, float]
    forward_barriers_ev: dict[Name, float]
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


class SweepPage(Input):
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
    """

    che: Conditions | None = None
    potential_response: PotentialResponse | None = None
    condition_sweep: SweepGrid
    steady_review: Review | None = None
    page: SweepPage = Field(default_factory=SweepPage)

    @model_validator(mode="after")
    def check_conditions(self):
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
        for row in grid.temperatures:
            if row.species_g_ev.keys() != self.species.keys() or set(row.forward_barriers_ev) != {
                step.ts for step in self.steps
            }:
                raise ValueError("sweep_temperature_requires_complete_species_and_barrier_energies")
        return self


def _temperature_document(base, case):
    if case is None:
        return base
    t = case.temperature_k
    return dict(
        base,
        species={
            name: dict(row, temperature_k=t, g_ev=case.species_g_ev[name])
            for name, row in base["species"].items()
        },
        steps=[
            dict(row, temperature_k=t, forward_barrier_ev=case.forward_barriers_ev[row["ts"]])
            for row in base["steps"]
        ],
    )


def _position_hash(grid_sha256, offset):
    return sha256(f"chem.compute.kinetic-sweep.v1:{grid_sha256}:{offset:d}".encode()).hexdigest()


def condition_sweep(data, solve):
    """Solve just the selected Cartesian product slice, starting each condition independently."""
    cfg = SweepNetwork.model_validate(data)
    canonical = cfg.model_dump(mode="json")
    canonical["page"] = SweepPage().model_dump(mode="json")
    if not cfg.condition_sweep.reservoir_cases:
        del canonical["condition_sweep"]["reservoir_cases"]
    if cfg.steady_review is None:
        del canonical["steady_review"]
    serialized = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # Match the canonical identity's mapping order in floating-point accumulation.
    base = json.loads(serialized)
    for key in ("condition_sweep", "page", "che", "potential_response"):
        del base[key]
    grid, page = cfg.condition_sweep, cfg.page
    cases = grid.temperatures or [None]
    convention = cfg.che or cfg.potential_response
    potentials = grid.potentials_v or [convention.potential_v if convention else None]
    ph_values = grid.ph_values or [cfg.che.ph if cfg.che else None]
    reservoirs = grid.reservoir_cases or [None]
    per_potential = len(ph_values) * len(reservoirs)
    per_temperature = len(potentials) * per_potential
    total = len(cases) * per_temperature
    version = "chem.compute.kinetic-sweep.v1"
    grid_sha256 = sha256(serialized).hexdigest()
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
        if ti not in by_temperature:
            by_temperature[ti] = _temperature_document(base, case)
        document = by_temperature[ti].copy()
        if reservoir is not None:
            document = with_reservoir_activities(document, reservoir)
        t = case.temperature_k if case else cfg.steps[0].temperature_k
        if convention:
            local = dict(convention.model_dump(exclude_none=True), potential_v=voltage)
            if case is not None:
                local["temperature_k"] = case.temperature_k
            if cfg.che:
                document["che"] = dict(local, ph=ph)
            else:
                document["potential_response"] = local
        row = {
            "index": index,
            "temperature_k": t,
            "potential_v": voltage,
            "ph": ph,
            "temperature_evidence": case.evidence if case else None,
        }
        if reservoir is not None:
            row["reservoir"] = reservoir.model_dump()
        try:
            prediction = solve(document)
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
        next_cursor=cursor.model_dump() if cursor else None,
    )
