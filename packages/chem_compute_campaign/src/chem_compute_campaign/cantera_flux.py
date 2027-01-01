"""Re-evaluate instantaneous gas source terms at one recorded surface endpoint."""

import math
from typing import Any

from pydantic import Field

from .cantera_kinetics import CanteraSurfaceInput, _load_cantera, _surface_inventory, _surface_state
from .cantera_project import ProjectMechanism, project_yaml
from .cantera_rate_plot import _point, checked_comparison
from .kinetic_handoff import Input, Name
from .kinetics_inference_forward import digest
from .open_kinetics import Positive


class CanteraReactionFlux(Input):
    """One recorded transient endpoint, not a steady solve, integrated yield or rate control."""

    prediction: dict[str, Any] = Field(description="Complete cantera_surface prediction with temperature_comparison.")
    species: Name = Field(description="One recorded gas product or feed species.")
    temperature_k: Positive
    time_s: Positive = Field(description="Exact stored transient_horizon_s. No interpolation or integration.")
    limit: int = Field(default=8, ge=1, le=32, description="Largest gross contributions; totals include all reactions.")
    project_mechanism: ProjectMechanism | None = Field(
        default=None, description="For project YAML only, explicitly repeat the original project path and SHA256."
    )


def reaction_flux(data, *, read_mechanism=None):
    request = CanteraReactionFlux.model_validate(data)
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
        prediction_sha256=digest(raw), condition_index=index, mechanism=result.mechanism,
        mechanism_file_sha256=result.provenance.mechanism_file_sha256, cantera_version=result.cantera_version,
        gas_phase=result.gas_phase, surface_phase=result.surface_phase,
        surface_source_sha256=surface_id, surface_evidence="each_row" if first.surface_source_sha256 else "prediction_only",
        feed_evidence="each_row" if first.feed else "prediction_only", pressure_pa=result.standard_state.gas_pressure_pa,
        mole_fractions=feed,
    )
    summary = dict(
        type="cantera_reaction_flux", basis="instantaneous_gas_interface_not_yield_or_rate_control",
        temperature_k=request.temperature_k, time_s=request.time_s, species=request.species, units=grid.rate_units,
        recorded=point, source=source, time_integrations=0,
    )
    coverage = raw["temperature_comparison"]["conditions"][index].get("coverage")
    # Preserve the recorded value for inspection on a source conflict, but
    # never consult a mechanism for an inconsistent receipt.
    if not surface_id:
        source["surface_evidence"] = "conflict"
        return dict(summary, status="unavailable", reason="inconsistent_cantera_mechanism_or_initial_coverages")
    if (legacy or not coverage or result.units.get("pressure") != "Pa"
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
        surface_coverages=coverage, time_s=request.time_s, selectivity_products=[request.species],
    )
    yaml = project_yaml(config, read_mechanism) if project else None
    surface, gas, _, actual, *_ = _surface_state(config, ct, yaml)
    equations = surface.reaction_equations()
    if actual != hashes or equations != request.prediction.get("reaction_equations"):
        raise ValueError("cantera_mechanism_or_reaction_order_mismatch")
    if set(coverage) != set(surface.species_names):
        raise ValueError("cantera_incomplete_endpoint_coverage")
    indices, _, _ = _surface_inventory(surface)
    k = indices[gas.name].start + gas.species_index(request.species)
    forward, reverse = surface.forward_rates_of_progress, surface.reverse_rates_of_progress
    parts = []
    for i, equation in enumerate(equations):
        a = surface.reactant_stoich_coeff(k, i)
        b = surface.product_stoich_coeff(k, i)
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
    return dict(**totals, roundoff_allowance=allowance, contributions=parts[:request.limit],
                omitted_count=max(0, len(parts) - request.limit))
