"""Bounded Cantera surface-phase runs with explicit provenance."""

import math
from collections.abc import Collection, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field, ValidationError, model_validator
from scipy.constants import Avogadro, Boltzmann, elementary_charge

from .cantera_project import ProjectMechanism, project_yaml
from .kinetic_handoff import Input, Name
from .kinetics_inference_forward import digest
from .open_kinetics import (
    _TRANSIENT_ATOL,
    _TRANSIENT_RTOL,
    Amount,
    OpenNetwork,
    Positive,
    _check_barrier_step,
    _compile,
    _kinetic_composition,
    _surface_amount_scale,
    open_transient,
)

_MECHANISMS = {
    "ptcombust.yaml": {"gas": "gas", "surface": "Pt_surf"},
    "diamond.yaml": {"gas": "gas", "surface": "diamond_100"},
}


class CanteraSurfaceInput(Input):
    mechanism: Literal["ptcombust.yaml", "diamond.yaml"] | ProjectMechanism
    gas_phase: Name = "gas"
    surface_phase: Name
    temperature_k: Positive
    additional_temperatures_k: list[Positive] = Field(
        # Match the open kinetic sweep summary page: one reference + 63 solves.
        default_factory=list, max_length=63,
        description="Independent fixed-feed endpoints for selectivity_products relative to temperature_k.",
    )
    pressure_pa: Positive
    gas_mole_fractions: dict[Name, Amount] = Field(min_length=1, max_length=128)
    surface_coverages: dict[Name, Amount] = Field(min_length=1, max_length=128)
    time_s: Positive
    sample_times_s: list[Amount] = Field(default_factory=list, max_length=128)
    expected_site_density_mol_cm2: Positive | None = None
    steady_state: bool = False
    steady_tolerance_s_inv: Positive = 1e-8
    selectivity_products: list[Name] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def validate_phase_and_times(self):
        if self.additional_temperatures_k:
            if not self.selectivity_products:
                raise ValueError("cantera_temperature_comparison_requires_selectivity_products")
            temperatures = [self.temperature_k, *self.additional_temperatures_k]
            if len(set(temperatures)) != len(temperatures):
                raise ValueError("cantera_comparison_temperatures_must_be_distinct")
        if isinstance(self.mechanism, str):
            expected = _MECHANISMS[self.mechanism]
            if self.gas_phase != expected["gas"] or self.surface_phase != expected["surface"]:
                raise ValueError("cantera_phase_not_allowed_for_declared_mechanism")
        if self.sample_times_s and (
            self.sample_times_s != sorted(set(self.sample_times_s))
            or self.sample_times_s[-1] > self.time_s
        ):
            raise ValueError("cantera_sample_times_must_be_ordered_within_horizon")
        if abs(math.fsum(self.gas_mole_fractions.values()) - 1.0) > 1e-10:
            raise ValueError("cantera_gas_mole_fractions_must_sum_to_one")
        if abs(math.fsum(self.surface_coverages.values()) - 1.0) > 1e-10:
            raise ValueError("cantera_surface_coverages_must_sum_to_one")
        return self


class CanteraBarrierSensitivity(Input):
    transition_state: Name
    shift_ev: Annotated[float, Field(gt=0, le=0.05)]
    flux_drift_tolerance_per_site_s: Positive | None = Field(
        default=None,
        description=(
            "Maximum product flux change across the final sample pair for steady control. "
            "Omit to use the network residual tolerance per reference site."
        ),
    )


class CanteraMappedInput(Input):
    network: OpenNetwork
    site_density_mol_cm2: Positive
    site_density_ref: Name
    source: Name
    selectivity_products: list[Name] = Field(default_factory=list, max_length=32)
    sensitivity: CanteraBarrierSensitivity | None = None


class CanteraCondition(Input):
    id: Name
    input: CanteraMappedInput


class _ConditionEnvelope(Input):
    id: Name
    input: dict


class _Comparison[Condition](Input):
    conditions: list[Condition] = Field(min_length=1, max_length=16)
    detail: Literal["summary", "full"] = "summary"

    @model_validator(mode="after")
    def distinct_conditions(self):
        if len({row.id for row in self.conditions}) != len(self.conditions):
            raise ValueError("cantera_comparison_condition_ids_must_be_distinct")
        return self


class CanteraComparisonInput(_Comparison[CanteraCondition]):
    """Public contract for fully specified physical inputs."""


def cantera_schema(mode):
    if mode == "gas":
        from .cantera_flux import CanteraGasInput

        return CanteraGasInput.model_json_schema()
    if mode == "surface":
        return CanteraSurfaceInput.model_json_schema()
    if mode == "mapped":
        return CanteraMappedInput.model_json_schema()
    if mode == "compare":
        return CanteraComparisonInput.model_json_schema()
    if mode == "rate_plot":
        from .cantera_rate_plot import CanteraRatePlot

        return CanteraRatePlot.model_json_schema()
    if mode == "rate_sensitivity":
        from .cantera_sensitivity import RateSensitivity

        return RateSensitivity.model_json_schema()
    if mode == "reaction_flux":
        from .cantera_flux import CanteraReactionFlux

        return CanteraReactionFlux.model_json_schema()
    if mode == "history_window":
        from .cantera_rate_plot import CanteraHistoryWindow

        return CanteraHistoryWindow.model_json_schema()
    raise ValueError("cantera_schema_requires_gas_surface_mapped_compare_rate_plot_history_window_reaction_flux_or_rate_sensitivity")


def _load_cantera():
    try:
        import cantera as ct
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            "cantera_dependency_unavailable: use schema=backend_probe; retry in a compatible "
            "runtime or use schema=external_kinetics_replay for matched closed-network evidence"
        ) from exc
    return ct


def _bundled_data(ct):
    return Path(ct.__file__).resolve().parent / "data"


def cantera_capabilities(*, module_found):
    runtime = dict(
        runtime_status="unavailable",
        import_status="not_found",
        runtime_version=None,
        native_model_executed=False,
        native_operations={
            "cantera_gas": {"status": "unavailable", "mechanisms": []},
            "cantera_surface": {"status": "unavailable", "mechanisms": []},
            "cantera_mapped": {"status": "unavailable"},
        },
        condition_limits={
            "electrochemical_potential": "unsupported",
            "pH": "unsupported_without_internal_open_kinetics",
            "standard_state": "fixed_ideal_gas_partial_and_standard_pressures_for_mapping",
            "dynamic_inventory": "unsupported_use_internal_open_kinetics",
            "potential_protocol": "unsupported_use_internal_open_kinetics",
            "coverage_interactions": "mechanism_defined_only",
            "non_equilibrium": "fixed_gas_reservoirs",
            "selectivity": "molar_net_interface_gas_production",
            "rate_control": "paired_mapped_barrier_sensitivity_only",
        },
        recovery={
            "retry_discovery": {
                "task": {"task_family": "microkinetics", "schema": "backend_probe"}
            },
            "other_runtime": "retry_the_same_handoff_in_a_compatible_mcp_runtime",
            "coverage_replay": "matched_closed_network_only",
            "unsupported_conditions": "use_internal_open_kinetics_with_original_inputs",
        },
    )
    if not module_found:
        runtime["unavailable_reason"] = "module_not_found"
        return runtime
    try:
        ct = _load_cantera()
    except ValueError:
        runtime.update(import_status="import_failed", unavailable_reason="dependency_import_failed")
        return runtime
    runtime.update(import_status="importable", runtime_version=ct.__version__)
    interface = getattr(ct, "Interface", None)
    if not all(
        callable(getattr(interface, method, None))
        for method in ("advance_coverages", "get_net_production_rates")
    ):
        runtime["unavailable_reason"] = "required_interface_api_missing"
        return runtime
    bundle = _bundled_data(ct)
    mechanisms = [
        name
        for name in _MECHANISMS
        if (bundle / name).is_file() and (bundle / "gri30.yaml").is_file()
    ]
    native = runtime["native_operations"]
    gases = [name for name in ("h2o2.yaml", "gri30.yaml") if (bundle / name).is_file()]
    if gases and callable(getattr(ct, "Solution", None)):
        native["cantera_gas"] = dict(status="available", mechanisms=gases, basis="instantaneous_feed_TPX")
    if mechanisms and callable(getattr(interface, "advance_coverages_to_steady_state", None)):
        native["cantera_surface"] = {
            "status": "available", "mechanisms": mechanisms,
            "project_mechanism": "self_contained_surface_yaml_requires_project_path_and_sha256",
        }
    else:
        native["cantera_surface"]["reason"] = "bundled_mechanism_or_steady_api_missing"
    if all(
        callable(getattr(ct, name, None))
        for name in (
            "Solution",
            "Species",
            "ConstantCp",
            "Reaction",
            "InterfaceArrheniusRate",
        )
    ):
        native["cantera_mapped"]["status"] = "available"
    else:
        native["cantera_mapped"]["reason"] = "required_network_construction_api_missing"
    if any(row["status"] == "available" for row in native.values()):
        runtime["runtime_status"] = "available"
    else:
        runtime["unavailable_reason"] = "no_supported_native_operation"
    return runtime


def _surface_inventory(surface):
    """Index every phase in the interface's native kinetics order, including C(d)."""
    indices = {}
    compositions = {}
    for phase in (surface, *surface.adjacent.values()):
        number = surface.phase_index(phase.name)
        # Cantera 3.1 mischecks the first integer argument against the
        # phase count. Use only the first offset and verify the entire slice.
        start = surface.kinetics_species_index(0, number)
        indices[phase.name] = slice(start, start + phase.n_species)
        if surface.kinetics_species_names[indices[phase.name]] != phase.species_names:
            raise ValueError("cantera_interface_species_order_mismatch")
        for index, species in enumerate(phase.species(), start):
            for element, count in species.composition.items():
                if element not in compositions:
                    compositions[element] = np.zeros(surface.n_total_species)
                compositions[element][index] = count
    sizes = np.array([species.size for species in surface.species()])
    return indices, compositions, sizes


def _check_gas_pressure(gas, pressure):
    if not math.isclose(gas.P, pressure, rel_tol=1e-10, abs_tol=0):
        raise ValueError("cantera_gas_pressure_out_of_range")


def _rates(surface, gas, inventory, tolerance):
    indices, compositions, sizes = inventory
    production = surface.net_production_rates
    gross = surface.creation_rates + surface.destruction_rates
    net = production[indices[surface.name]]
    derivative = net * sizes / surface.site_density
    gross_derivative = gross[indices[surface.name]] * sizes / surface.site_density
    gas_net = production[indices[gas.name]]
    progress = surface.net_rates_of_progress
    forward = surface.forward_rates_of_progress
    reverse = surface.reverse_rates_of_progress
    if not all(np.isfinite(row).all() for row in (
        production, gross, derivative, gross_derivative, progress, forward, reverse,
    )):
        raise ValueError("cantera_surface_nonfinite_rates")
    if (
        not np.isfinite(surface.coverages).all()
        or surface.coverages.min() < -1e-11
        or not math.isclose(math.fsum(surface.coverages), 1.0, abs_tol=1e-9, rel_tol=0)
    ):
        raise ValueError("cantera_surface_site_inventory_violation")
    return {
        "species_net_production": dict(zip(surface.species_names, net.tolist(), strict=True)),
        "gas_species_net_production": dict(zip(gas.species_names, gas_net.tolist(), strict=True)),
        "bulk_species_net_production": {
            phase.name: dict(zip(
                phase.species_names, production[indices[phase.name]].tolist(), strict=True
            ))
            for phase in surface.adjacent.values() if phase.name != gas.name
        },
        "element_balance_error": {
            name: math.fsum(weights * production) for name, weights in compositions.items()
        },
        "site_balance_derivative_s_inv": math.fsum(derivative),
        "residual_resolution_s_inv": float(np.spacing(gross_derivative).max() * surface.n_reactions),
        "gas_flux_resolution": dict(zip(
            gas.species_names,
            np.maximum(
                np.spacing(gross[indices[gas.name]]) * surface.n_reactions,
                tolerance * surface.site_density,
            ).tolist(),
            strict=True,
        )),
        "coverage_derivative_s_inv": dict(
            zip(surface.species_names, derivative.tolist(), strict=True)
        ),
        "max_abs_coverage_derivative_s_inv": float(np.max(np.abs(derivative))),
        "forward_rates_of_progress": forward.tolist(),
        "reverse_rates_of_progress": reverse.tolist(),
        "net_rates_of_progress": progress.tolist(),
    }


def _selectivity(
    products: Collection[str], gas_rates: Mapping[str, float], flux_resolution: Mapping[str, float],
) -> dict[str, float] | None:
    fluxes = {name: gas_rates[name] for name in products}
    total = math.fsum(fluxes.values())
    resolution = math.fsum(flux_resolution[name] for name in products)
    if total > resolution and all(value >= 0 for value in fluxes.values()):
        return {name: value / total for name, value in fluxes.items()}
    return None


def _validate_products(products, available):
    if len(set(products)) != len(products):
        raise ValueError("cantera_selectivity_products_must_be_distinct")
    if set(products) - set(available):
        raise ValueError("cantera_selectivity_product_must_be_gas_species")


def cantera_surface_transient(data, *, read_mechanism=None):
    config = CanteraSurfaceInput.model_validate(data)
    ct = _load_cantera()
    # Pin once for the entire isothermal comparison, including the reference.
    project = None
    if isinstance(config.mechanism, ProjectMechanism):
        project = project_yaml(config, read_mechanism)
    baseline = _surface_endpoint(config, ct, project)
    if not config.additional_temperatures_k:
        return baseline

    products = config.selectivity_products
    rows = [_temperature_row(baseline, baseline, products)]
    for temperature in config.additional_temperatures_k:
        # Start each isotherm from the supplied coverages, not the previous endpoint.
        try:
            result = _surface_endpoint(config.model_copy(update={"temperature_k": temperature}), ct, project)
        except (ValueError, ArithmeticError) as exc:
            rows.append(dict(temperature_k=temperature, status="failed", reason=str(exc)))
            continue
        rows.append(_temperature_row(result, baseline, products))
    baseline["temperature_comparison"] = dict(
        sampling="independent_isotherms_same_initial_coverages_and_fixed_feed",
        reference_temperature_k=config.temperature_k,
        endpoint_kind=baseline["endpoint_kind"],
        transient_horizon_s=config.time_s,
        rate_units=baseline["units"]["gas_net_interface_production"],
        conditions=rows,
        failed=sum(row["status"] == "failed" for row in rows),
    )
    return baseline


def surface_source_digest(result: dict[str, Any]) -> str:
    """Bind each isotherm to its actual mechanism, selected phases and starting surface."""
    return digest(dict(
        cantera_version=result["cantera_version"], mechanism=result["mechanism"],
        mechanism_file_sha256=result["provenance"]["mechanism_file_sha256"],
        gas_phase=result["gas_phase"], surface_phase=result["surface_phase"],
        initial_coverages=result["initial_coverages"],
    ))


def _temperature_row(result, baseline, products):
    def flux_status(point, name):
        # Reuse the native endpoint's signed, resolution-filtered interface fluxes.
        flux = point["non_equilibrium"]["gas_net_interface_fluxes"].get(name)
        if flux is None:
            return "unresolved"
        return "net_production" if flux > 0 else "net_consumption"

    comparable = all(
        not point["steady"]["requested"] or point["steady"]["status"] == "within_tolerance"
        for point in (result, baseline)
    )
    statuses = {name: flux_status(result, name) for name in products}

    rates = result["rates"]
    production = rates["gas_species_net_production"]
    reference = baseline["rates"]["gas_species_net_production"]
    ratios = {}
    for name in products:
        ratio = None
        if comparable and statuses[name] == flux_status(baseline, name) == "net_production":
            value = production[name] / reference[name]
            if math.isfinite(value) and value > 0:
                ratio = value
        ratios[name] = ratio
    state = result["standard_state"]
    feed = {k: v for k, v in state["gas_composition"].items() if v > 0}
    # Keep feed consumption observable without adding reactants to the
    # product denominator or duplicating the rates of co-fed products.
    extra = sorted(feed.keys() - statuses.keys())
    surface_id = surface_source_digest(result)
    return dict(
        temperature_k=result["temperature_k"], status="evaluated",
        feed=dict(
            pressure_pa=state["gas_pressure_pa"], mole_fractions=feed,
            gas_species_net_production={name: production[name] for name in extra},
            gas_flux_resolution={name: rates["gas_flux_resolution"][name] for name in extra},
        ),
        transient_horizon_s=result["history"][-1]["time_s"],
        surface_source_sha256=surface_id,
        carbon_source_sha256=digest([surface_id, result["product_carbon_atoms"]]),
        steady=result["steady"], coverage=result["coverage"],
        gas_species_net_production={name: production[name] for name in products},
        gas_flux_resolution={name: rates["gas_flux_resolution"][name] for name in products},
        gas_flux_status=statuses, rate_ratio_to_reference=ratios,
        element_balance_error=rates["element_balance_error"],
        selectivity=result["selectivity"],
    )


def _surface_state(config, ct, project):
    try:
        if project is None:
            bundle = _bundled_data(ct)
            mechanism = config.mechanism
            surface = ct.Interface(str(bundle / mechanism), config.surface_phase)
            provenance = {
                name: sha256((bundle / name).read_bytes()).hexdigest()
                for name in (mechanism, "gri30.yaml")
            }
            policy = "allowlisted_bundled_mechanism"
            source = f"Cantera {ct.__version__} bundled mechanism {mechanism}"
        else:
            mechanism = config.mechanism.path
            yaml, reaction_count = project
            surface = ct.Interface(yaml=yaml, name=config.surface_phase)
            if surface.n_reactions != reaction_count:
                raise ValueError("cantera_project_reactions_not_fully_loaded")
            provenance = {mechanism: config.mechanism.sha256}
            policy = "sha256_bound_self_contained_project_yaml"
            source = f"Cantera {ct.__version__} project mechanism {mechanism}"
        gas = surface.adjacent[config.gas_phase]
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"cantera_mechanism_load_failed:{exc}") from exc
    # ThermoPhase bounds apply to all species within a phase. The interface
    # uses the same temperature for every phase, including adjacent solids.
    phases = [surface, *surface.adjacent.values()]
    minimum = max(phase.min_temp for phase in phases)
    maximum = min(phase.max_temp for phase in phases)
    if not minimum <= config.temperature_k <= maximum:
        raise ValueError(f"cantera_temperature_outside_phase_thermo_range:{minimum:g}..{maximum:g}K")
    if not np.isfinite(surface.site_density) or surface.site_density <= 0:
        raise ValueError("cantera_surface_site_density_unavailable")
    gas_names = set(gas.species_names)
    if set(config.gas_mole_fractions) - gas_names:
        raise ValueError("cantera_unknown_gas_species")
    surface_names = set(surface.species_names)
    if set(config.surface_coverages) - surface_names:
        raise ValueError("cantera_unknown_surface_species")
    _validate_products(config.selectivity_products, gas_names)
    if config.expected_site_density_mol_cm2 is not None:
        expected = config.expected_site_density_mol_cm2 * 10.0
        if not np.isclose(surface.site_density, expected, rtol=1e-8, atol=1e-15):
            raise ValueError("cantera_site_density_mismatch")
    try:
        gas.TPX = config.temperature_k, config.pressure_pa, config.gas_mole_fractions
        surface.TP = config.temperature_k, config.pressure_pa
        for phase in surface.adjacent.values():
            phase.TP = config.temperature_k, config.pressure_pa
        surface.coverages = config.surface_coverages
    except ct.CanteraError as exc:
        raise ValueError(f"cantera_surface_state_initialization_failed:{exc}") from exc
    _check_gas_pressure(gas, config.pressure_pa)
    return surface, gas, mechanism, provenance, policy, source, minimum, maximum


def _surface_endpoint(config, ct, project):
    surface, gas, mechanism, provenance, policy, source, minimum, maximum = _surface_state(config, ct, project)
    inventory = _surface_inventory(surface)
    initial = dict(zip(surface.species_names, surface.coverages.tolist(), strict=True))
    sample_times = sorted(set([*config.sample_times_s, config.time_s]))
    history = []
    elapsed = 0.0
    for time_s in sample_times:
        if time_s > elapsed:
            try:
                surface.advance_coverages(time_s - elapsed, max_steps=20000)
            except ct.CanteraError as exc:
                raise ValueError(
                    f"cantera_surface_integration_failed_at_s:{time_s:g}:{exc}"
                ) from exc
        elapsed = time_s
        history.append(
            dict(
                time_s=time_s,
                coverages=dict(zip(surface.species_names, surface.coverages.tolist(), strict=True)),
                rates=_rates(surface, gas, inventory, config.steady_tolerance_s_inv),
            )
        )
    if config.steady_state:
        try:
            surface.advance_coverages_to_steady_state()
        except ct.CanteraError as exc:
            raise ValueError(f"cantera_surface_steady_solver_failed:{exc}") from exc
    final_rates = (
        _rates(surface, gas, inventory, config.steady_tolerance_s_inv)
        if config.steady_state else history[-1]["rates"]
    )
    final = dict(zip(surface.species_names, surface.coverages.tolist(), strict=True))
    gas_driven_flux = {
        name: value
        for name, value in final_rates["gas_species_net_production"].items()
        if abs(value) > final_rates["gas_flux_resolution"][name]
    }
    return {
        "type": "cantera_surface_transient",
        "kind": "prediction",
        "engine": "Cantera",
        "cantera_version": ct.__version__,
        "mechanism": mechanism,
        "gas_phase": config.gas_phase,
        "surface_phase": config.surface_phase,
        "temperature_k": config.temperature_k,
        "thermo_temperature_range_k": {"minimum": minimum, "maximum": maximum},
        "reaction_equations": surface.reaction_equations(),
        "standard_state": {
            "gas_pressure_pa": config.pressure_pa,
            "gas_reference_pressure_pa": gas.reference_pressure,
            "surface_reference_pressure_pa": surface.reference_pressure,
            "gas_composition": dict(zip(gas.species_names, gas.X.tolist(), strict=True)),
            "site_density_mol_cm2": float(surface.site_density * 0.1),
            "site_density_native_kmol_m2": float(surface.site_density),
        },
        "units": {
            "temperature": "K",
            "pressure": "Pa",
            "coverages": "fraction_of_surface_sites",
            "surface_net_production": "kmol_m^-2_s^-1",
            "gas_net_interface_production": "kmol_m^-2_s^-1",
            "bulk_net_interface_production": "kmol_m^-2_s^-1",
            "element_balance_error": "kmol_m^-2_s^-1",
            "gas_flux_resolution": "kmol_m^-2_s^-1",
            "reaction_rates_of_progress": "kmol_m^-2_s^-1",
            "coverage_derivative": "s^-1",
        },
        "initial_coverages": initial,
        "history": history,
        "coverage": final,
        "rates": final_rates,
        "endpoint_kind": "steady_solve" if config.steady_state else "transient",
        "selectivity": _selectivity(
            config.selectivity_products,
            final_rates["gas_species_net_production"],
            final_rates["gas_flux_resolution"],
        ),
        "selectivity_basis": "molar_net_interface_gas_production",
        # Names can be aliases. Record explicit zeros as distinct from missing composition.
        "product_carbon_atoms": {
            name: gas.species(name).composition.get("C", 0.0) for name in config.selectivity_products
        },
        "non_equilibrium": {
            "status": "reservoir_driven" if gas_driven_flux else "net_flux_unresolved",
            "gas_net_interface_fluxes": gas_driven_flux,
            "interpretation": (
                "fixed gas reservoirs drive an open surface network"
                if gas_driven_flux
                else "no gas-phase net interface production resolved at the requested scale"
            ),
        },
        "steady": {
            "requested": config.steady_state,
            "status": (
                "within_tolerance"
                if max(
                    final_rates["max_abs_coverage_derivative_s_inv"],
                    final_rates["residual_resolution_s_inv"],
                ) <= config.steady_tolerance_s_inv
                else "unresolved"
            ),
            "residual_s_inv": final_rates["max_abs_coverage_derivative_s_inv"],
            "residual_resolution_s_inv": final_rates["residual_resolution_s_inv"],
            "tolerance_s_inv": config.steady_tolerance_s_inv,
        },
        "provenance": {
            "source": source,
            "execution": "native_local_surface_interface",
            "configuration_policy": policy,
            "mechanism_file_sha256": provenance,
            "scientific_qualification": "not_assessed",
        },
    }


def _mapped_pressure(network, reservoir):
    pressure = math.fsum(network.species[name].pressure_bar for name in reservoir) * 1e5
    if not math.isfinite(pressure) or pressure <= 0:
        raise ValueError("cantera_requires_positive_total_ideal_gas_pressure")
    return pressure


def _mapped_phases(ct, network, density, temperature, names, reservoir, rows):
    pressure = _mapped_pressure(network, reservoir)
    rt = ct.gas_constant * temperature
    energy_scale = elementary_charge * Avogadro * 1e3

    def species(name):
        row = network.species[name]
        native = ct.Species(names[name], _kinetic_composition(row.formula))
        energy = row.g_ev * energy_scale
        if name in reservoir:
            energy += rt * math.log(ct.one_atm / (row.standard_pressure_bar * 1e5))
        native.thermo = ct.ConstantCp(1, 10000, ct.one_atm, [temperature, energy, 0.0, 0.0])
        return native

    gas = ct.Solution(name="gas", thermo="ideal-gas", species=[species(n) for n in reservoir])
    gas.TPX = temperature, pressure, {names[n]: network.species[n].pressure_bar for n in reservoir}
    _check_gas_pressure(gas, pressure)
    surface = ct.Interface(
        name="surface",
        thermo="ideal-surface",
        kinetics="surface",
        species=[species(n) for n in network.initial],
        adjacent=[gas],
    )
    capacity = math.fsum(network.pools.values())
    # Native coverages divide by all sites. Reference-site amounts use
    # the reference density as their concentration scale instead.
    surface.site_density = density * capacity
    surface.TP = temperature, pressure
    standards = dict.fromkeys(network.initial, density) | {
        name: network.species[name].standard_pressure_bar * 1e5 / rt for name in reservoir
    }
    for row in rows:
        reactants, products = row["reactants"], row["products"]
        scale = math.prod(standards[n] ** count for n, count in reactants.items())
        # At this temperature the input already contains the Eyring exponent.
        coefficient = row["forward_s_inv"] * density / scale
        reaction = ct.Reaction(
            {names[n]: count for n, count in reactants.items()},
            {names[n]: count for n, count in products.items()},
            ct.InterfaceArrheniusRate(coefficient, 0.0, 0.0),
        )
        surface.add_reaction(reaction)
    surface.coverages = {names[n]: value / capacity for n, value in network.initial.items()}
    return gas, surface, pressure, standards


def _mapped_preflight(config):
    """Validate mapped species and compile stoichiometry without loading Cantera or integrating."""
    network = config.network
    if any(
        s.charge or (s.sites and list(s.sites.values()) != [1]) for s in network.species.values()
    ):
        raise ValueError("cantera_mapping_requires_neutral_monodentate_species")
    if any(step.coverage_barrier for step in network.steps):
        raise ValueError("cantera_mapping_does_not_support_coverage_barriers")
    weights, reservoir, left, right, rates = _compile(network)
    if any(network.species[n].pressure_bar is None for n in reservoir):
        raise ValueError("cantera_mapping_requires_explicit_ideal_gas_pressure_and_standard")
    _validate_products(config.selectivity_products, reservoir)
    return weights, reservoir, left, right, rates


def _mapped_integration(config, ct):
    """Cross-check a neutral, fixed-temperature, ideal-gas open network."""
    network = config.network
    weights, reservoir, left, right, rates = _mapped_preflight(config)
    density = config.site_density_mol_cm2 * 10
    pool_capacities = np.array(list(network.pools.values()))
    surface_scale = _surface_amount_scale(pool_capacities, weights)
    capacity = math.fsum(network.pools.values())
    if not math.isfinite(density * capacity) or density * capacity <= 0:
        raise ValueError("cantera_mapping_total_site_density_out_of_range")
    model = network.model_dump(mode="json", exclude_none=True)
    internal = open_transient(model)
    temperature = network.steps[0].temperature_k
    names = {n: f"CC{i}" for i, n in enumerate(network.species)}
    try:
        gas, surface, pressure, standards = _mapped_phases(
            ct, network, density, temperature, names, reservoir, rates
        )
        gas_indices = [surface.kinetics_species_names.index(n) for n in gas.species_names]
        surface_stoichiometry_abs = np.abs(
            right[:, : len(network.initial)] - left[:, : len(network.initial)]
        ).T
        order = [*network.initial, *reservoir]
        reverse_scale = [
            math.prod(standards[name] ** power for name, power in zip(order, powers, strict=True))
            for powers in right
        ]
        native_reverse = surface.reverse_rate_constants * np.asarray(reverse_scale) / density
        forward_scale = [
            math.prod(standards[name] ** power for name, power in zip(order, powers, strict=True))
            for powers in left
        ]
        native_forward = surface.forward_rate_constants * np.asarray(forward_scale) / density
        expected_forward = np.array([r["forward_s_inv"] for r in rates])
        expected_reverse = np.array([r["reverse_s_inv"] for r in rates])
        if not np.allclose(native_forward, expected_forward, rtol=2e-9, atol=0):
            raise ValueError("cantera_mapped_forward_rate_mismatch")
        if not np.allclose(native_reverse, expected_reverse, rtol=2e-9, atol=0):
            raise ValueError("cantera_mapped_reverse_rate_mismatch")

        elapsed = 0.0
        snapshots = []
        for time_s in sorted(set([*network.sample_times_s, network.time_s])):
            if time_s > elapsed:
                surface.advance_coverages(
                    time_s - elapsed, rtol=_TRANSIENT_RTOL, atol=_TRANSIENT_ATOL, max_steps=20000
                )
            elapsed = time_s
            amounts = surface.coverages * capacity
            pool_totals = weights @ amounts
            pool_errors = pool_totals - pool_capacities
            coverage = dict(zip(network.initial, amounts.tolist(), strict=True))
            site_error = math.fsum(amounts) - capacity
            if not np.allclose(
                pool_totals, pool_capacities, rtol=1e-9, atol=1e-11 * np.minimum(1, pool_capacities)
            ) or np.any(amounts < -1e-11 * surface_scale):
                raise ValueError("cantera_mapped_site_inventory_violation")
            gas_flux = dict(
                zip(
                    reservoir,
                    (surface.net_production_rates[gas_indices] / density).tolist(),
                    strict=True,
                )
            )
            fwd = surface.forward_rates_of_progress / density
            rev = surface.reverse_rates_of_progress / density
            gross = surface_stoichiometry_abs @ (fwd + rev)
            gross_gas = (surface.creation_rates + surface.destruction_rates)[gas_indices] / density
            if not (
                np.isfinite(gross).all() and np.isfinite(gross_gas).all()
                and all(map(math.isfinite, gas_flux.values()))
            ):
                raise ValueError("cantera_mapped_nonfinite_rates")
            gas_floor = dict(zip(
                reservoir,
                np.maximum(network.residual_tolerance_s_inv, np.spacing(gross_gas) * len(rates)).tolist(),
                strict=True,
            ))
            derivative = np.abs(surface.get_net_production_rates(surface) / density)
            snapshots.append(
                dict(
                    time_s=time_s,
                    coverage=coverage,
                    site_balance_error=site_error,
                    pool_balance_error_per_reference_site=dict(
                        zip(network.pools, pool_errors.tolist(), strict=True)
                    ),
                    reservoir_production_per_site_s=gas_flux,
                    gas_flux_resolution_per_site_s=gas_floor,
                    surface_residual_per_site_s=float(derivative.max()),
                    residual_s_inv=float((derivative / surface_scale).max()),
                    residual_resolution_s_inv=float((np.spacing(gross) / surface_scale).max()) * len(rates),
                    forward_flux_per_site_s=fwd.tolist(),
                    reverse_flux_per_site_s=rev.tolist(),
                    selectivity=_selectivity(config.selectivity_products, gas_flux, gas_floor),
                )
            )
    except (RuntimeError, ArithmeticError) as exc:
        raise ValueError(f"cantera_mapped_integration_failed:{exc}") from exc
    final = snapshots[-1]
    matched_history = {row["time_s"]: row for row in internal["history"]}
    matched_history[network.time_s] = {
        "coverage": internal["coverage"],
        "production_per_site_s": internal["reservoir_production_per_site_s"],
    }
    return dict(
        type="cantera_mapped_open_network",
        status="evaluated",
        source=config.source,
        network_sha256=digest(model),
        cantera_version=ct.__version__,
        temperature_k=temperature,
        gas_pressure_pa=pressure,
        site_density_mol_cm2=config.site_density_mol_cm2,
        site_density_ref=config.site_density_ref,
        total_surface_site_density_mol_cm2=config.site_density_mol_cm2 * capacity,
        site_pool_capacities_per_reference_site=network.pools,
        gas_standard_pressures_bar={n: network.species[n].standard_pressure_bar for n in reservoir},
        reaction_order=[row["ts"] for row in rates],
        native_species_names=names,
        normalization="per_reference_site",
        history=snapshots,
        endpoint=final,
        steady=dict(
            residual_policy="site_capacity_v1",
            status="within_endpoint_tolerance"
            if max(final["residual_s_inv"], final["residual_resolution_s_inv"])
            <= network.residual_tolerance_s_inv
            else "unresolved",
            residual_s_inv=final["residual_s_inv"],
            residual_resolution_s_inv=final["residual_resolution_s_inv"],
            tolerance_s_inv=network.residual_tolerance_s_inv,
        ),
        comparison=dict(
            max_abs_coverage_difference=max(
                abs(v - internal["coverage"][n]) for n, v in final["coverage"].items()
            ),
            max_abs_reservoir_flux_difference_per_site_s=max(
                abs(v - internal["reservoir_production_per_site_s"][n])
                for n, v in final["reservoir_production_per_site_s"].items()
            ),
            max_relative_reverse_rate_difference=float(
                np.max(np.abs(native_reverse / expected_reverse - 1))
            ),
            max_relative_forward_rate_difference=float(
                np.max(np.abs(native_forward / expected_forward - 1))
            ),
            max_abs_log_equilibrium_ratio_difference=float(
                np.max(
                    np.abs(
                        np.log(native_forward / expected_forward)
                        - np.log(native_reverse / expected_reverse)
                    )
                )
            ),
            history_max_abs_coverage_difference=max(
                abs(value - matched_history[row["time_s"]]["coverage"][name])
                for row in snapshots
                for name, value in row["coverage"].items()
            ),
            history_max_abs_reservoir_flux_difference_per_site_s=max(
                abs(value - matched_history[row["time_s"]]["production_per_site_s"][name])
                for row in snapshots
                for name, value in row["reservoir_production_per_site_s"].items()
            ),
            scipy_residual_s_inv=internal["residual_s_inv"],
        ),
        scientific_qualification="not_assessed",
    )


def _mapped_input(data):
    network = data.get("network") if isinstance(data, dict) else None
    if isinstance(network, dict):
        if {"che", "potential_response", "potential_protocol"} & network.keys():
            raise ValueError(
                "cantera_mapping_does_not_support_electrochemical_conditions: use model=open"
            )
        if network.get("film_boundary"):
            raise ValueError("cantera_mapping_does_not_support_dynamic_inventory: use model=open")
    return CanteraMappedInput.model_validate(data)


def cantera_mapped_transient(data):
    return _mapped_with_sensitivity(_mapped_input(data), _load_cantera())


def _mapped_with_sensitivity(config, ct):
    measurement = config.sensitivity
    if measurement is None:
        return _mapped_integration(config, ct)
    steps = config.network.steps
    target = next((step for step in steps if step.ts == measurement.transition_state), None)
    if target is None:
        raise ValueError("cantera_sensitivity_requires_declared_transition_state")
    result = _mapped_integration(config, ct)
    try:
        _check_barrier_step(target.forward_barrier_ev, measurement.shift_ev, target.temperature_k)
    except ValueError as exc:
        result["sensitivity"] = dict(
            status="unresolved", **measurement.model_dump(), reason=str(exc)
        )
        return result
    endpoints = []
    for sign in (-1, 1):
        changed = config.model_dump(mode="json", exclude={"sensitivity"})
        for step in changed["network"]["steps"]:
            if step["ts"] == measurement.transition_state:
                step["forward_barrier_ev"] += sign * measurement.shift_ev
        try:
            perturbed = _mapped_integration(CanteraMappedInput.model_validate(changed), ct)
        except (ValueError, ArithmeticError) as exc:
            result["sensitivity"] = dict(
                status="unresolved", **measurement.model_dump(), reason=str(exc)
            )
            return result
        endpoints.append(perturbed)
    low_run, high_run = endpoints
    low, high = (row["endpoint"] for row in endpoints)
    span = 2 * measurement.shift_ev
    result["sensitivity"] = dict(
        status="evaluated",
        method="paired_transition_state_energy_central_difference",
        scope="finite_time_fixed_initial_and_reservoirs",
        **measurement.model_dump(),
        coverage_per_ev={
            name: (value - low["coverage"][name]) / span for name, value in high["coverage"].items()
        },
        reservoir_flux_per_site_s_per_ev={
            name: (value - low["reservoir_production_per_site_s"][name]) / span
            for name, value in high["reservoir_production_per_site_s"].items()
        },
        selectivity_per_ev={
            name: (value - low["selectivity"][name]) / span
            for name, value in high["selectivity"].items()
        }
        if all(row["selectivity"] is not None for row in (low, result["endpoint"], high))
        else None,
    )
    if config.selectivity_products:
        result["sensitivity"]["steady_control"] = _steady_control(
            config, low_run, result, high_run, span
        )
    return result


def _steady_control(config, low, baseline, high, span):
    runs = (low, baseline, high)
    tolerance = config.network.residual_tolerance_s_inv
    drift_limit = config.sensitivity.flux_drift_tolerance_per_site_s or tolerance
    window = dict(
        criterion="cantera_terminal_pair_residual_and_product_flux.v1",
        flux_drift_tolerance_per_site_s=drift_limit,
    )
    if any(len(run["history"]) < 2 for run in runs):
        return dict(status="steady_window_unresolved", reason="requires_two_sample_times", **window)
    drift = max(
        abs(
            run["history"][-1]["reservoir_production_per_site_s"][name]
            - run["history"][-2]["reservoir_production_per_site_s"][name]
        )
        for run in runs for name in config.selectivity_products
    )
    window["max_product_flux_drift_per_site_s"] = drift
    if any(
        max(row["residual_s_inv"], row["residual_resolution_s_inv"]) > tolerance
        for run in runs for row in run["history"][-2:]
    ):
        return dict(status="steady_window_unresolved", reason="surface_residual_unresolved", **window)
    if drift > drift_limit:
        return dict(status="steady_window_unresolved", reason="product_flux_drift_exceeds_tolerance", **window)
    factor = -Boltzmann * baseline["temperature_k"] / (elementary_charge * span)
    products = {}
    for name in config.selectivity_products:
        endpoints = [run["endpoint"] for run in runs]
        fluxes = [row["reservoir_production_per_site_s"][name] for row in endpoints]
        selectivities = [(row["selectivity"] or {}).get(name, 0.0) for row in endpoints]
        if any(
            flux <= row["gas_flux_resolution_per_site_s"][name] or fraction <= 0
            for row, flux, fraction in zip(endpoints, fluxes, selectivities, strict=True)
        ):
            products[name] = dict(status="positive_resolved_production_required")
            continue
        products[name] = dict(
            status="evaluated",
            rate_control=factor * (math.log(fluxes[-1]) - math.log(fluxes[0])),
            selectivity_control=factor * (math.log(selectivities[-1]) - math.log(selectivities[0])),
        )
    return dict(status="sampled_window_stationary", products=products, dimensionless=True, **window)


def branch_comparison_inputs(data):
    """Check the declared product denominator before offering a comparison, not a scientific verdict."""
    config = _Comparison[_ConditionEnvelope].model_validate(data)
    products = None
    if len(config.conditions) < 2:
        raise ValueError("multiple_branch_conditions_required")
    for row in config.conditions:
        mapped = _mapped_input(row.input)
        _, reservoir, *_ = _mapped_preflight(mapped)
        _mapped_pressure(mapped.network, reservoir)
        times = mapped.network.sample_times_s
        if times and (times != sorted(set(times)) or times[-1] > mapped.network.time_s):
            raise ValueError("ordered_sample_times_within_horizon_required")
        if mapped.sensitivity and not any(
            step.ts == mapped.sensitivity.transition_state for step in mapped.network.steps
        ):
            raise ValueError("cantera_sensitivity_requires_declared_transition_state")
        selected = mapped.selectivity_products
        if len(selected) < 2 or (products is not None and set(selected) != set(products)):
            raise ValueError("common_branch_products_required")
        products = selected
    return [row.id for row in config.conditions], products


def cantera_compare(data):
    """Evaluate each complete condition independently and retain point failures."""
    # Validate batch identity once. Validate each physical input independently
    # so a malformed saddle in one condition cannot discard the other runs.
    config = _Comparison[_ConditionEnvelope].model_validate(data)
    ct = _load_cantera()
    rows = []
    for row in config.conditions:
        try:
            result = _mapped_with_sensitivity(_mapped_input(row.input), ct)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_url=False)[0]
            field = ".".join(map(str, error["loc"]))
            rows.append(dict(id=row.id, status="failed", field=field, reason=error["msg"]))
            continue
        except (ValueError, ArithmeticError) as exc:
            rows.append(dict(id=row.id, status="failed", reason=str(exc)))
            continue
        if config.detail == "summary":
            result.pop("history")
        rows.append(dict(id=row.id, **result))
    return dict(
        type="cantera_condition_comparison",
        detail=config.detail,
        evaluated=sum(row["status"] == "evaluated" for row in rows),
        failed=sum(row["status"] == "failed" for row in rows),
        conditions=rows,
        scientific_qualification="not_assessed",
    )
