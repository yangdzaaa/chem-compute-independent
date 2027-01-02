"""Re-evaluate instantaneous gas source terms at a recorded transient state."""

import math
from hashlib import sha256
from typing import Literal

from pydantic import Field

from .cantera_archive import ArchiveReference
from .cantera_kinetics import (
    CanteraSurfaceInput,
    _bundled_data,
    _check_gas_pressure,
    _load_cantera,
    _rates,
    _surface_inventory,
    _surface_state,
    surface_source_digest,
)
from .cantera_project import ProjectMechanism, project_yaml
from .cantera_rate_plot import _point, checked_comparison, checked_history
from .kinetic_handoff import Input, Name
from .kinetics_inference_forward import digest
from .open_kinetics import Amount, Positive


class CanteraReactionFlux(Input):
    """One recorded transient sample, not a steady solve, integrated yield or rate control."""

    prediction: dict | ArchiveReference = Field(
        description='Full cantera_surface required_followups[0] or {"archive":{"path":"run.json"}}. '
        'Reuse returned prediction_archive as archive to pin project and file.'
    )
    species: Name = Field(description="One recorded gas product or feed species.")
    temperature_k: Positive
    time_s: Amount = Field(
        description="Exact history time at reference temperature or recorded transient horizon at other temperatures."
    )
    element: Name | None = Field(
        default=None, description="Optional exact mechanism element (e.g. C) for all-phase instantaneous balance, "
        "including surface accumulation; not outlet yield or atom provenance."
    )
    surface_intermediate: Name | None = Field(
        default=None, description="Exact surface species for a simultaneous directional balance, competing "
        "consumption shares and coverage residual at this state, not gas selectivity.")
    limit: int = Field(default=8, ge=1, le=32, description="Largest gross contributions; totals include all reactions.")
    project_mechanism: ProjectMechanism | None = Field(
        default=None, description="For project YAML only, explicitly repeat the original project path and SHA256."
    )


def _history_sample(request):
    raw = request.prediction
    result, times = checked_history(raw)
    if request.temperature_k != result.temperature_k or request.time_s not in times:
        raise ValueError("cantera_recorded_history_temperature_and_time_required")
    index = times.index(request.time_s)
    rates = result.history[index].rates
    name = request.species
    composition = result.standard_state.gas_composition
    if name not in composition or name not in rates.gas_species_net_production or name not in rates.gas_flux_resolution:
        raise ValueError("cantera_recorded_species_rate_required")
    value = rates.gas_species_net_production[name]
    floor = rates.gas_flux_resolution[name]
    point = dict(
        raw_rate=value, gas_flux_resolution=floor,
        gas_flux_status="unresolved" if abs(value) <= floor else "net_production" if value > 0 else "net_consumption",
    )
    sample = raw["history"][index]
    source = dict(
        history_index=index, transient_horizon_s=times[-1],
        subsequent_steady_solve_excluded=result.endpoint_kind == "steady_solve",
        surface_source_sha256=surface_source_digest(raw), surface_evidence="prediction_only",
        feed_evidence="prediction_only", mole_fractions={k: v for k, v in composition.items() if v > 0},
        progress_source="saved_history",
    )
    if "temperature_comparison" in raw:
        _, first, surface_id, _, _ = checked_comparison(raw)
        source.update(condition_index=0, surface_source_sha256=surface_id,
                      denominator_species=sorted(first.gas_species_net_production))
    return result, source, point, sample.get("coverages")


def _comparison_endpoint(request):
    raw = request.prediction
    result, first, surface_id, feed, legacy = checked_comparison(raw)
    grid = result.temperature_comparison
    if grid.endpoint_kind != "transient" or request.time_s != grid.transient_horizon_s:
        raise ValueError("cantera_exact_transient_endpoint_required")
    index = next((i for i, row in enumerate(grid.conditions) if row.temperature_k == request.temperature_k), None)
    if index is None:
        raise ValueError("cantera_recorded_temperature_required")
    row = grid.conditions[index]
    _, point = _point(row, request.species, False, result.rates if index == 0 else None)
    point.pop("plotted", None)
    if "raw_rate" not in point:
        raise ValueError("cantera_recorded_species_rate_required")
    source = dict(
        condition_index=index, transient_horizon_s=grid.transient_horizon_s,
        surface_source_sha256=surface_id, surface_evidence="each_row" if first.surface_source_sha256 else "prediction_only",
        feed_evidence="each_row" if first.feed else "prediction_only", mole_fractions=feed,
        progress_source="reevaluated_at_saved_endpoint", denominator_species=sorted(first.gas_species_net_production),
    )
    coverage = raw["temperature_comparison"]["conditions"][index].get("coverage")
    return result, source, point, None if legacy else coverage


def reaction_flux(data, *, read_mechanism=None):
    request = CanteraReactionFlux.model_validate(data)
    raw = request.prediction
    if "temperature_comparison" not in raw or request.temperature_k == raw.get("temperature_k"):
        result, source, point, coverage = _history_sample(request)
    else:
        result, source, point, coverage = _comparison_endpoint(request)
    source.update(
        prediction_sha256=digest(raw), mechanism=result.mechanism, pressure_pa=result.standard_state.gas_pressure_pa,
        mechanism_file_sha256=result.provenance.mechanism_file_sha256, cantera_version=result.cantera_version,
        gas_phase=result.gas_phase, surface_phase=result.surface_phase, selectivity_basis=result.selectivity_basis,
        denominator_species=source.get("denominator_species") or (
            sorted(result.product_carbon_atoms) if result.product_carbon_atoms else None
        ),
        coverage_sha256=digest(coverage) if coverage else None,
    )
    summary = dict(
        type="cantera_reaction_flux", basis="instantaneous_gas_interface_not_yield_or_rate_control",
        temperature_k=request.temperature_k, time_s=request.time_s, species=request.species,
        units=result.units["gas_net_interface_production"],
        recorded=point, source=source, time_integrations=0,
    )
    # Preserve the recorded value for inspection on a source conflict, but
    # never consult a mechanism for an inconsistent receipt.
    if not source["surface_source_sha256"]:
        source["surface_evidence"] = "conflict"
        return dict(summary, status="unavailable", reason="inconsistent_cantera_mechanism_or_initial_coverages")
    if (not coverage or result.units.get("pressure") != "Pa"
            or result.units.get("coverages") != "fraction_of_surface_sites"):
        return dict(summary, status="unavailable", reason="cantera_endpoint_state_or_units_missing")
    try:
        flux = _replay(request, source, coverage, read_mechanism)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return dict(summary, status="unavailable", reason=str(exc)[:400])
    # The resolution floor is a reporting convention, not permission to accept
    # a different saved state. Allow roundoff from coverage normalization only.
    if not math.isclose(flux["net"], point["raw_rate"], rel_tol=1e-9, abs_tol=flux["roundoff_allowance"]):
        return dict(summary, status="unavailable", reason="cantera_saved_flux_mismatch")
    return dict(summary, status="evaluated", **flux)


def _replay(request, source, coverage, read_mechanism):
    ct = _load_cantera()
    if ct.__version__ != source["cantera_version"]:
        raise ValueError("cantera_version_mismatch")
    project = request.project_mechanism
    hashes = source["mechanism_file_sha256"]
    policy = request.prediction["provenance"].get("configuration_policy")
    if project:
        if (policy != "sha256_bound_self_contained_project_yaml" or project.path != source["mechanism"]
                or hashes != {project.path: project.sha256}):
            raise ValueError("cantera_project_mechanism_mismatch")
    elif policy != "allowlisted_bundled_mechanism":
        raise ValueError("cantera_explicit_project_mechanism_required")
    config = CanteraSurfaceInput(
        mechanism=project or source["mechanism"], gas_phase=source["gas_phase"], surface_phase=source["surface_phase"],
        temperature_k=request.temperature_k, pressure_pa=source["pressure_pa"], gas_mole_fractions=source["mole_fractions"],
        surface_coverages=coverage, time_s=source["transient_horizon_s"], selectivity_products=[request.species],
    )
    yaml = project_yaml(config, read_mechanism) if project else None
    surface, gas, _, actual, *_ = _surface_state(config, ct, yaml)
    equations = surface.reaction_equations()
    if actual != hashes or equations != request.prediction.get("reaction_equations"):
        raise ValueError("cantera_mechanism_or_reaction_order_mismatch")
    if set(coverage) != set(surface.species_names):
        raise ValueError("cantera_incomplete_endpoint_coverage")
    inventory = _surface_inventory(surface)
    indices, compositions, _ = inventory
    k = indices[gas.name].start + gas.species_index(request.species)
    forward, reverse = surface.forward_rates_of_progress, surface.reverse_rates_of_progress
    if "history_index" in source:
        rates = request.prediction["history"][source["history_index"]]["rates"]
        if request.prediction["units"].get("reaction_rates_of_progress") != "kmol_m^-2_s^-1":
            raise ValueError("cantera_history_progress_units_required")
        for direction, computed in (("forward", forward), ("reverse", reverse)):
            saved = rates.get(f"{direction}_rates_of_progress")
            if (not isinstance(saved, list) or len(saved) != len(equations)
                    or any(type(v) not in (int, float) or v < 0 or not math.isclose(v, w, rel_tol=1e-9)
                           for v, w in zip(saved, computed, strict=True))):
                raise ValueError("cantera_saved_progress_mismatch")
        forward, reverse = rates["forward_rates_of_progress"], rates["reverse_rates_of_progress"]
    result = _parts(surface, k, equations, forward, reverse, request.limit)
    if request.element is not None:
        result["element_balance"] = _element_balance(request.element, surface, gas, indices, compositions)
    name = request.surface_intermediate
    if name is not None:
        if name not in coverage:
            result["surface_balance"] = dict(status="unavailable", reason="unknown_surface_intermediate",
                                             species=name, available_species=surface.species_names)
            return result
        fraction = float(surface.coverages[surface.species_index(name)])
        if not math.isclose(fraction, coverage[name], rel_tol=1e-9, abs_tol=1e-15):
            raise ValueError("cantera_saved_coverage_mismatch")
        index = indices[surface.name].start + surface.species_index(name)
        balance = _parts(surface, index, equations, forward, reverse, request.limit, cancel_spectators=True)
        steady = request.prediction.get("steady")
        tolerance = steady.get("tolerance_s_inv") if isinstance(steady, dict) else None
        if type(tolerance) not in (float, int) or not math.isfinite(tolerance) or tolerance <= 0:
            result["surface_balance"] = dict(status="unavailable", reason="cantera_coverage_tolerance_required",
                                             species=name)
            return result
        state = _rates(surface, gas, inventory, tolerance)
        residual = state["max_abs_coverage_derivative_s_inv"]
        resolution = state["residual_resolution_s_inv"]
        loss = balance["consumption"]
        for row in balance["contributions"]:
            row["consumption_share"] = row["consumption"] / loss if loss > balance["roundoff_allowance"] else None
        result["surface_balance"] = dict(
            status="evaluated", species=name, phase=surface.name, coverage_fraction=fraction,
            units="kmol_m^-2_s^-1", basis="directional_surface_turnover_cancel_unchanged_species_not_product_yield",
            coverage_derivative_s_inv=state["coverage_derivative_s_inv"][name],
            stationarity=dict(max_abs_coverage_derivative_s_inv=residual, residual_resolution_s_inv=resolution,
                              tolerance_s_inv=tolerance, within_tolerance=max(residual, resolution) <= tolerance),
            **balance)
    return result


def _parts(surface, k, equations, forward, reverse, limit, *, cancel_spectators=False):
    parts = []
    for i, equation in enumerate(equations):
        a = surface.reactant_stoich_coeff(k, i)
        b = surface.product_stoich_coeff(k, i)
        if cancel_spectators:
            a, b = max(a - b, 0), max(b - a, 0)
        if not (a or b):
            continue
        production = float(b * forward[i] + a * reverse[i])
        consumption = float(a * forward[i] + b * reverse[i])
        if not all(math.isfinite(x) and x >= 0 for x in (production, consumption)):
            raise ValueError("cantera_invalid_directional_flux")
        parts.append(dict(reaction_index=i, equation=equation, production=production, consumption=consumption,
                          net=production - consumption))
    parts.sort(key=lambda r: r["production"] + r["consumption"], reverse=True)
    totals = {key: math.fsum(row[key] for row in parts) for key in ("production", "consumption", "net")}
    allowance = math.ulp(max(totals["production"], totals["consumption"])) * 64 * surface.n_reactions
    return dict(**totals, roundoff_allowance=allowance, contributions=parts[:limit],
                omitted_count=max(0, len(parts) - limit))


def _element_balance(element, surface, gas, indices, compositions):
    """All species at the verified state, independent of the product list and reaction display limit."""
    if element not in compositions:
        return dict(status="unavailable", element=element, reason="element_not_in_mechanism",
                    available_elements=sorted(compositions))
    production = surface.net_production_rates
    weights = compositions[element]
    phases = {}
    for phase in (surface, *surface.adjacent.values()):
        kind = "surface" if phase.name == surface.name else "gas" if phase.name == gas.name else "bulk"
        species = {}
        for i, name in enumerate(phase.species_names, indices[phase.name].start):
            count = float(weights[i])
            if not count:
                continue
            rate = float(production[i])
            if not math.isfinite(count * rate):
                return dict(status="unavailable", element=element, reason="nonfinite_element_flux")
            species[name] = dict(atoms=count, species_net=rate, element_net=count * rate)
        phases[phase.name] = dict(kind=kind, species=species,
                                  element_net=math.fsum(row["element_net"] for row in species.values()))
    return dict(
        status="evaluated", element=element, basis="instantaneous_interface_sources_at_replayed_state",
        units="kmol_element_m^-2_s^-1", species_units="kmol_m^-2_s^-1", phases=phases,
        residual=math.fsum(row["element_net"] for phase in phases.values() for row in phase["species"].values()),
        interpretation="Positive surface net is accumulation rate, not inventory. Fixed gas: no outlet yield "
                       "or attribution of product atoms to individual feeds.",
    )


class CanteraGasInput(Input):
    """Homogeneous gas rates at independent feed states. No residence time or reactor model implied."""

    mechanism: Literal["h2o2.yaml", "gri30.yaml"]
    gas_mole_fractions: dict[Name, Amount] = Field(min_length=1, max_length=128)
    temperatures_k: list[Positive] = Field(min_length=1, max_length=64)
    pressure_pa: Positive
    target_species: Name


def _retain_gas_leaders(rows):
    # A net top-ten can hide every sink, or a large reversible exchange.
    # Keep the same leading reaction indices visible at the other temperatures.
    indices = set()
    for row in rows:
        parts = row["contributions"]
        leaders = row["leaders"] = {}
        for name, key, sign in (("production", "production", 1), ("consumption", "consumption", 1),
                                ("net_source", "net", 1), ("net_sink", "net", -1)):
            best = max(parts, key=lambda part: sign * part[key], default=None)
            floor = row["roundoff_allowance"] if key == "net" else 0
            leaders[name] = None
            if best and sign * best[key] > floor:
                leaders[name] = best["reaction_index"]
                indices.add(best["reaction_index"])
    for row in rows:
        parts = row["contributions"]
        row["contributions"] = parts[:10] + [p for p in parts[10:] if p["reaction_index"] in indices]
        row["omitted_count"] = len(parts) - len(row["contributions"])


def gas_flux(data):
    cfg = CanteraGasInput.model_validate(data)
    if abs(math.fsum(cfg.gas_mole_fractions.values()) - 1.0) > 1e-10:
        raise ValueError("cantera_gas_mole_fractions_must_sum_to_one")
    if len(set(cfg.temperatures_k)) != len(cfg.temperatures_k):
        raise ValueError("cantera_comparison_temperatures_must_be_distinct")
    ct = _load_cantera()
    raw = (_bundled_data(ct) / cfg.mechanism).read_bytes()
    rows = []
    try:
        gas = ct.Solution(yaml=raw.decode())
        unknown = (set(cfg.gas_mole_fractions) | {cfg.target_species}) - set(gas.species_names)
        if unknown:
            raise ValueError(f"cantera_unknown_gas_species:{sorted(unknown)}")
        k = gas.species_index(cfg.target_species)
        for t in cfg.temperatures_k:
            gas.TPX = t, cfg.pressure_pa, cfg.gas_mole_fractions
            _check_gas_pressure(gas, cfg.pressure_pa)
            f, r = gas.forward_rates_of_progress, gas.reverse_rates_of_progress
            balance = _parts(gas, k, gas.reaction_equations(), f, r, gas.n_reactions, cancel_spectators=True)
            native = float(gas.net_production_rates[k])
            if not math.isfinite(native) or abs(native - balance["net"]) > balance["roundoff_allowance"]:
                raise ValueError("cantera_gas_flux_balance_mismatch")
            # Large forward/reverse exchange need not imply a large net contribution.
            parts = balance["contributions"]
            parts.sort(key=lambda row: abs(row["net"]), reverse=True)
            for part in parts:
                i = part["reaction_index"]
                part.update(forward_rop=float(f[i]), reverse_rop=float(r[i]),
                            target_net_stoich=gas.product_stoich_coeff(k, i) - gas.reactant_stoich_coeff(k, i))
            rows.append(dict(temperature_k=t, native_net=native,
                             within_thermo_range=gas.min_temp <= t <= gas.max_temp, **balance))
    except ct.CanteraError as exc:
        raise ValueError("cantera_gas_state_failed") from exc
    _retain_gas_leaders(rows)
    return dict(type="cantera_gas_instantaneous", basis="independent_feed_TPX_not_steady_yield_or_rate_control",
                units="kmol_m^-3_s^-1", contributions_order="top_10_absolute_net_plus_cross_temperature_leaders_zero_based_totals_over_all_steps",
                cantera_version=ct.__version__, mechanism_sha256=sha256(raw).hexdigest(),
                phase=gas.name, conditions=rows, **cfg.model_dump())
