"""Piecewise-constant potential on a spatial continuous-time Markov chain."""

import math
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass

from scipy.constants import Boltzmann, elementary_charge

from .lattice_kmc_interactions import corrected_rate
from .lattice_kmc_model import Rate, _rates, canonical_json


@dataclass(frozen=True)
class StagedRates:
    boundaries: tuple[float, ...]
    rates: tuple[list[Rate], ...]

    def stage_at(self, time_s):
        return bisect_right(self.boundaries, time_s)

    def report(self, model, indices, hazard_method):
        protocol = model.network.potential_protocol
        che = model.network.che
        field = "che" if che else "potential_response"
        return {
            "evidence": protocol.evidence,
            "hazard_method": hazard_method,
            "production_conditions": (
                "driven" if any(time > model.equilibration_s for time in self.boundaries)
                else "constant"
            ),
            "rate_row_count": len(model.rules),
            "stages": [
                {
                    "start_s": start,
                    "end_s": stage.end_time_s,
                    "potential_v": stage.potential_v,
                    **({"ph": che.ph if stage.ph is None else stage.ph} if che else {}),
                    "reservoir_activity_overrides": stage.reservoir_activities.copy(),
                    "rates": [
                        {
                            "rule_id": model.rules[index].id,
                            "forward_s_inv": rates[index].forward,
                            "reverse_s_inv": rates[index].reverse,
                            field: deepcopy(rates[index].provenance.get(field)),
                        }
                        for index in indices
                    ],
                }
                for start, stage, rates in zip(
                    (0.0, *self.boundaries), protocol.stages, self.rates, strict=True,
                )
            ],
        }

    def anchor(self, time_s, last_event_s):
        stage = self.stage_at(time_s)
        return max(last_event_s, self.boundaries[stage - 1]) if stage else last_event_s

    def direction_enabled(self, start_s, end_s, rule, forward):
        first = self.stage_at(start_s)
        stop = bisect_right(self.boundaries, math.nextafter(end_s, -math.inf)) + 1
        return any(
            (rates[rule].forward if forward else rates[rule].reverse)
            for rates in self.rates[first:stop]
        )

    def terminal_zero_start(self, compiled, state, time_s, last_event_s):
        enabled = set()
        for instance in compiled.instances:
            observed = tuple(state[site] for site in instance.sites)
            if observed == instance.before:
                enabled.add((instance.rule_index, True))
            elif observed == instance.after:
                enabled.add((instance.rule_index, False))
        # With occupancy unchanged, any positive enabled future phase permits
        # evolution again. An earlier positive phase is the left edge of the
        # contiguous dormant tail.
        current = self.stage_at(time_s)
        for stage in range(len(self.rates) - 1, -1, -1):
            rates = self.rates[stage]
            if any((rates[index].forward if forward else rates[index].reverse)
                   for index, forward in enabled):
                if stage >= current:
                    return None
                return max(last_event_s, self.boundaries[stage])
        return last_event_s


def _check_stage_balance(model, interactions, reference, rates, index):
    if interactions is None:
        return
    temperature = model.thermodynamics.temperature_k
    kbt = Boltzmann / elementary_charge * temperature
    for rule, before, after, row in zip(
        model.rules, reference, rates, interactions.report["rules"], strict=True
    ):
        for delta in row["pair_delta_bounds_ev"]:
            split = row["barrier_split"]
            corrected_rate(after.forward, -split / kbt, delta)
            corrected_rate(after.reverse, (1 - split) / kbt, delta)
        field = "che" if model.network.che else "potential_response"
        if rule.local_balance is None or field not in after.provenance:
            continue
        shift = (
            after.provenance["upstream_rate"]["reaction_ev"]
            - before.provenance["upstream_rate"]["reaction_ev"]
        )
        if not (after.forward and after.reverse):
            raise ValueError(f"lattice_potential_stage_balance_requires_positive_rates:{index}:{rule.id}")
        old_activities = before.provenance["reservoir_activities"]
        activities = after.provenance["reservoir_activities"]
        reservoir_shift = math.fsum(
            kbt * count * (math.log(activities[name]) - math.log(old_activities[name]))
            for name, count in after.reservoir_change.items()
        )
        grand_change = math.fsum((rule.local_balance.delta_omega_ev, shift, reservoir_shift))
        residual = math.fsum((math.log(after.forward), -math.log(after.reverse), grand_change / kbt))
        if not math.isfinite(residual) or abs(residual) > model.thermodynamics.log_ratio_tolerance:
            raise ValueError(f"lattice_potential_stage_balance_mismatch:{index}:{rule.id}")
        after.provenance[field]["local_balance_at_stage"] = {
            "delta_omega_ev": grand_change,
            "base_log_residual": residual,
            "source": rule.local_balance.source,
        }


def _with_activities(network, overrides, reference):
    if not overrides:
        return network
    for name in overrides:
        species = network.species.get(name)
        if species is None or species.sites:
            raise ValueError(f"lattice_potential_stage_activity_requires_reservoir:{name}")
        if any(
            name in rate.reservoir_change and "upstream_rate" not in rate.provenance
            for rate in reference
        ):
            raise ValueError(f"lattice_potential_stage_activity_cannot_rescale_supplied_rate:{name}")
    species = {
        name: row.model_copy(update={
            "activity": overrides[name], "pressure_bar": None, "standard_pressure_bar": None,
            "ideal_solution": None,
        }) if name in overrides else row
        for name, row in network.species.items()
    }
    return network.model_copy(update={"species": species})


def compile_staged_rates(model, reference, interactions):
    binding = model.network
    if binding is None or binding.potential_protocol is None:
        return None
    protocol = binding.potential_protocol
    response = binding.che or binding.potential_response
    if response is None:
        raise ValueError("lattice_potential_protocol_requires_grand_energy_grid_or_CHE")
    if binding.che and protocol.stages[0].ph not in (None, binding.che.ph):
        raise ValueError("lattice_potential_protocol_first_stage_must_match_CHE_ph")
    if protocol.stages[0].potential_v != response.potential_v:
        if binding.che:
            raise ValueError("lattice_potential_protocol_first_stage_must_match_CHE_target")
        raise ValueError("lattice_potential_protocol_first_stage_must_match_grid_target")
    if protocol.stages[0].reservoir_activities:
        raise ValueError("lattice_potential_protocol_first_stage_uses_reference_activities")
    ends = [stage.end_time_s for stage in protocol.stages]
    if ends != sorted(set(ends)) or ends[-1] != model.end_time_s:
        raise ValueError("lattice_potential_protocol_end_times_must_cover_trajectory")
    rates_by_stage = [reference]
    # Local to one immutable network. Keep every switch (including repeated
    # conditions) in the hazard schedule, reusing only compiled rates.
    field = "che" if binding.che else "potential_response"
    compiled = {}
    for index, stage in enumerate(protocol.stages[1:], 1):
        if model.inventory.keys() & stage.reservoir_activities.keys():
            raise ValueError(f"lattice_potential_stage_overrides_finite_inventory_activity:{index}")
        changes = {"potential_v": stage.potential_v}
        if stage.ph is not None:
            changes["ph"] = stage.ph
        key = canonical_json((changes, stage.reservoir_activities))
        if key in compiled:
            rates_by_stage.append(compiled[key])
            continue
        try:
            network = _with_activities(binding.document, stage.reservoir_activities, reference)
            local_binding = binding.model_copy(update={
                "document": network, field: response.model_copy(update=changes),
            })
            rates = _rates(model.model_copy(update={"network": local_binding}))
            _check_stage_balance(model, interactions, reference, rates, index)
        except (ValueError, ArithmeticError, KeyError) as exc:
            raise ValueError(f"lattice_potential_stage_failed:{index}:{exc}") from exc
        compiled[key] = rates
        rates_by_stage.append(rates)
    return StagedRates(tuple(ends[:-1]), tuple(rates_by_stage))
