"""Data-only exchange with a separately run CatMAP model."""

import json
import math
from hashlib import sha256
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from scipy.constants import elementary_charge

from .kinetic_handoff import Input, Name, eyring_pair
from .open_kinetics import Amount, Count, OpenNetwork, Positive, _compile, _integrate_open_network

_FORMAT = "chem.compute.catmap-data.v1"
# CatMAP ed04f914, catmap/model.py:53-54 and 180-181. Only for declared
# 0.3.1 default kBT/h rates independently checked against rate_constant_map.
_CATMAP_031_KB_EV_K = 8.617332478e-5
_CATMAP_031_H_EV_S = 4.135667516e-15


def _payload_digest(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


class CatMapStep(Input):
    id: Name
    reactants: dict[Name, Count] = Field(min_length=1)
    products: dict[Name, Count] = Field(min_length=1)
    forward_barrier_ev: float = Field(ge=0)
    reverse_barrier_ev: float = Field(ge=0)
    evidence: Name


class CatMapRateReference(Input):
    """Opt in before the external calculation. Omitting this preserves SI replay."""

    convention: Literal["catmap_0.3.1_eyring"]
    method_profile: Name
    reference_state: Name


class CatMapExportInput(Input):
    model_profile: Name
    temperature_k: Positive
    pressure_bar: Positive
    gas_partial_pressures_bar: dict[Name, Amount] = Field(default_factory=dict, max_length=128)
    site_density_mol_cm2: Positive
    descriptor_names: list[Name] = Field(min_length=1, max_length=32)
    descriptor_values: list[list[float]] = Field(min_length=1, max_length=4096)
    barrier_reference_descriptor: list[float] = Field(min_length=1, max_length=32)
    species_names: list[Name] = Field(min_length=1, max_length=128)
    coverage_species: list[Name] = Field(min_length=1, max_length=128)
    selectivity_products: list[Name] = Field(default_factory=list, max_length=32)
    steps: list[CatMapStep] = Field(min_length=1, max_length=256)
    source: Name
    rate_reference: CatMapRateReference | None = None

    @model_validator(mode="after")
    def validate_grid(self):
        if len(set(self.descriptor_names)) != len(self.descriptor_names):
            raise ValueError("catmap_descriptor_names_must_be_distinct")
        if any(
            len(row) != len(self.descriptor_names) or any(not math.isfinite(value) for value in row)
            for row in self.descriptor_values
        ):
            raise ValueError("catmap_descriptor_grid_must_be_finite_and_rectangular")
        if len({tuple(row) for row in self.descriptor_values}) != len(self.descriptor_values):
            raise ValueError("catmap_descriptor_points_must_be_distinct")
        if self.barrier_reference_descriptor not in self.descriptor_values:
            raise ValueError("catmap_barrier_reference_requires_exported_descriptor_point")
        if self.rate_reference:
            for index, name in enumerate(self.descriptor_names):
                if name in ("temperature", "temperature_k") and any(
                    row[index] != self.temperature_k for row in self.descriptor_values
                ):
                    raise ValueError("catmap_native_rates_require_one_temperature_per_export")
        if len({step.id for step in self.steps}) != len(self.steps):
            raise ValueError("catmap_step_ids_must_be_distinct")
        declared = set(self.species_names)
        if len(declared) != len(self.species_names):
            raise ValueError("catmap_species_must_be_distinct")
        if len(set(self.coverage_species)) != len(self.coverage_species) or (
            set(self.coverage_species) - declared
        ):
            raise ValueError("catmap_coverage_species_must_be_distinct_and_declared")
        # A missing surface species (usually a vacancy) may be inferred by
        # site balance. Only an explicit partial pressure identifies a gas.
        gas_species = self.gas_partial_pressures_bar.keys()
        if len(set(self.selectivity_products)) != len(self.selectivity_products) or (
            set(self.selectivity_products) - gas_species
        ):
            raise ValueError("catmap_selectivity_products_must_be_declared_gas_species")
        if self.gas_partial_pressures_bar and (
            self.gas_partial_pressures_bar.keys() - (declared - set(self.coverage_species))
            or not math.isclose(
                math.fsum(self.gas_partial_pressures_bar.values()), self.pressure_bar
            )
        ):
            raise ValueError("catmap_partial_pressures_require_declared_gas_and_matching_total")
        if any((set(step.reactants) | set(step.products)) - declared for step in self.steps):
            raise ValueError("catmap_step_species_must_be_declared")
        return self


def catmap_export(data):
    config = CatMapExportInput.model_validate(data)
    payload = {
        "format": _FORMAT,
        "model_profile": config.model_profile,
        "conditions": {
            "temperature_k": config.temperature_k,
            "pressure_bar": config.pressure_bar,
            "gas_partial_pressures_bar": config.gas_partial_pressures_bar,
            "site_density_mol_cm2": config.site_density_mol_cm2,
        },
        "descriptors": {
            "names": config.descriptor_names,
            "values": config.descriptor_values,
            "barrier_reference": config.barrier_reference_descriptor,
        },
        "species_names": config.species_names,
        "coverage_species": config.coverage_species,
        "selectivity_products": config.selectivity_products,
        "steps": [step.model_dump(mode="json") for step in config.steps],
        "source": config.source,
        "execution_policy": "data_only_no_python_or_input_execution",
    }
    if config.rate_reference is not None:
        payload["rate_reference"] = config.rate_reference.model_dump(mode="json")
    return {
        "type": "catmap_data_export",
        "format": payload["format"],
        "payload": payload,
        "payload_sha256": _payload_digest(payload),
        "readback": {
            "status": "validated_data_only",
            "coverage_source": "external_catmap_replay_required",
            "scientific_qualification": "not_assessed",
        },
    }


class CatMapRatePair(Input):
    forward: Positive
    reverse: Positive


class CatMapCoveragePoint(Input):
    descriptor: list[float] = Field(min_length=1, max_length=32)
    coverage: dict[Name, float] = Field(min_length=1, max_length=128)
    net_gas_flux_per_site_s: dict[Name, float] | None = None
    native_rates_s_inv: dict[Name, CatMapRatePair] | None = Field(
        default=None, min_length=1, max_length=256,
        description="Directional rate_constant_map entries by exported step id at this descriptor.",
    )


class CatMapCoverageResult(Input):
    source_version: Name
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    points: list[CatMapCoveragePoint] = Field(min_length=1, max_length=4096)


class CatMapComparison(Input):
    network: OpenNetwork
    flux_tolerance_per_site_s: Positive


class CatMapReadbackInput(Input):
    payload: dict
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    result: CatMapCoverageResult | None = None
    comparison: CatMapComparison | None = None


def catmap_schema(mode):
    if mode == "export":
        return CatMapExportInput.model_json_schema()
    if mode == "readback":
        return CatMapReadbackInput.model_json_schema()
    raise ValueError("catmap_schema_requires_export_or_readback")


def catmap_readback(data):
    receipt = CatMapReadbackInput.model_validate(data)
    root = receipt.payload
    if root.get("format") != _FORMAT:
        raise ValueError("catmap_readback_requires_canonical_export")
    if _payload_digest(root) != receipt.payload_sha256:
        raise ValueError("catmap_readback_payload_digest_mismatch")
    conditions = root.get("conditions")
    descriptors = root.get("descriptors")
    if not isinstance(conditions, dict) or not isinstance(descriptors, dict):
        raise ValueError("catmap_readback_requires_canonical_export")
    checked = CatMapExportInput.model_validate(
        {
            "model_profile": root.get("model_profile"),
            "temperature_k": conditions.get("temperature_k"),
            "pressure_bar": conditions.get("pressure_bar"),
            "gas_partial_pressures_bar": conditions.get("gas_partial_pressures_bar"),
            "site_density_mol_cm2": conditions.get("site_density_mol_cm2"),
            "descriptor_names": descriptors.get("names"),
            "descriptor_values": descriptors.get("values"),
            "barrier_reference_descriptor": descriptors.get("barrier_reference"),
            "species_names": root.get("species_names"),
            "coverage_species": root.get("coverage_species"),
            "selectivity_products": root.get("selectivity_products", []),
            "steps": root.get("steps"),
            "source": root.get("source"),
            "rate_reference": root.get("rate_reference"),
        }
    )
    canonical = catmap_export(checked.model_dump(mode="json"))
    if canonical["payload"] != root or canonical["payload_sha256"] != receipt.payload_sha256:
        raise ValueError("catmap_readback_payload_digest_mismatch")
    if receipt.comparison is not None or checked.rate_reference is not None:
        canonical["comparison"] = dict(status="reference_descriptor_result_missing")
    if receipt.result is not None:
        expected = {tuple(row) for row in checked.descriptor_values}
        seen = set()
        unresolved_reference = None
        unverified_rates: set[tuple[float, ...]] = set()
        reference_floor: dict[str, float] = {}
        for row in receipt.result.points:
            descriptor = tuple(row.descriptor)
            if descriptor not in expected or descriptor in seen:
                raise ValueError("catmap_result_requires_distinct_exported_descriptor_points")
            seen.add(descriptor)
            if row.coverage.keys() != set(checked.coverage_species) or any(
                value < 0 or value > 1 for value in row.coverage.values()
            ):
                raise ValueError("catmap_result_requires_declared_coverage_fractions")
            if row.net_gas_flux_per_site_s is not None and (
                not checked.gas_partial_pressures_bar
                or row.net_gas_flux_per_site_s.keys() != checked.gas_partial_pressures_bar.keys()
            ):
                raise ValueError("catmap_result_requires_fluxes_for_declared_gas_species")
            if row.native_rates_s_inv is not None and checked.rate_reference is None:
                raise ValueError("catmap_native_rates_require_exported_rate_reference")
            # Only one descriptor is bound to this export's barriers and network.
            # Do not extend its native rate qualification to other grid points.
            if checked.rate_reference and row.descriptor != checked.barrier_reference_descriptor:
                unverified_rates.add(descriptor)
            if "comparison" in canonical and row.descriptor == checked.barrier_reference_descriptor:
                compared: dict[str, object]
                if receipt.comparison is None:
                    compared = dict(status="native_rate_network_required")
                else:
                    try:
                        compared = _compare_reference(checked, row, receipt.comparison, receipt.result.source_version)
                    except (ValueError, ArithmeticError) as exc:
                        compared = dict(status="comparison_failed", reason=str(exc))
                canonical["comparison"] = compared
                floor_by_species = compared.get("flux_discrepancy_floor_per_site_s")
                if isinstance(floor_by_species, dict):
                    reference_floor = floor_by_species
                if row.net_gas_flux_per_site_s is not None and compared.get("flow_status") != "within_tolerance":
                    unresolved_reference = row.descriptor
        canonical["result"] = receipt.result.model_dump(mode="json", exclude_none=True)
        canonical["readback"].update(
            status="external_coverage_replayed",
            coverage_source="caller_supplied_catmap_result",
            evidence_kind="caller_supplied_replay",
            evaluated_points=len(seen),
            missing_points=len(expected - seen),
        )
        # Retain the original observations in result. A contradicted reference
        # cannot establish net production or selectivity for that descriptor.
        fluxes = [
            value
            for row in receipt.result.points
            if row.net_gas_flux_per_site_s is not None and row.descriptor != unresolved_reference
            and tuple(row.descriptor) not in unverified_rates
            for name, value in row.net_gas_flux_per_site_s.items()
            if row.descriptor != checked.barrier_reference_descriptor or abs(value) > reference_floor.get(name, 0)
        ]
        selectivity = []
        if checked.selectivity_products:
            for row in receipt.result.points:
                flux = row.net_gas_flux_per_site_s
                if flux is None:
                    status = "missing_flux"
                    denominator = None
                    values = None
                elif row.descriptor == unresolved_reference or tuple(row.descriptor) in unverified_rates:
                    status = "comparison_unresolved"
                    denominator = None
                    values = None
                else:
                    product_flux = {
                        name: flux[name] for name in checked.selectivity_products
                    }
                    denominator = math.fsum(product_flux.values())
                    floor = (
                        math.fsum(reference_floor.get(name, 0) for name in product_flux)
                        if row.descriptor == checked.barrier_reference_descriptor else 0
                    )
                    status = (
                        "negative_net_product"
                        if any(value < 0 for value in product_flux.values())
                        else "unresolved_denominator"
                        if denominator <= max(1e-14, floor)
                        else "resolved"
                    )
                    values = (
                        {name: value / denominator for name, value in product_flux.items()}
                        if status == "resolved"
                        else None
                    )
                selectivity.append(
                    dict(
                        descriptor=row.descriptor,
                        products=list(checked.selectivity_products),
                        status=status,
                        denominator_per_site_s=denominator,
                        values=values,
                    )
                )
        canonical["readback"]["non_equilibrium"] = {
            "status": "reservoir_driven" if any(abs(value) > 1e-14 for value in fluxes)
            else "net_flux_unresolved",
            "positive_flux_points": sum(value > 1e-14 for value in fluxes),
            "negative_flux_points": sum(value < -1e-14 for value in fluxes),
            "flux_unit": "per_reference_site_s",
            "selectivity": selectivity if checked.selectivity_products else None,
        }
        if unresolved_reference is not None:
            canonical["readback"]["non_equilibrium"]["excluded_descriptor"] = unresolved_reference
        if unverified_rates:
            canonical["readback"]["non_equilibrium"]["non_reference_replay_only"] = [
                list(pt) for pt in sorted(unverified_rates)
            ]
    return dict(
        canonical,
        type="catmap_data_readback",
    )


def _reference_conditions_match(export: CatMapExportInput) -> bool:
    """ThermodynamicScaler treats logPressure as log10(total pressure)."""
    targets = {
        "temperature": export.temperature_k, "temperature_k": export.temperature_k,
        "pressure": export.pressure_bar, "pressure_bar": export.pressure_bar,
        "logPressure": math.log10(export.pressure_bar),
    }
    return all(
        name not in targets or math.isclose(
            value, targets[name], rel_tol=1e-12, abs_tol=1e-12 if name == "logPressure" else 0.0
        )
        for name, value in zip(export.descriptor_names, export.barrier_reference_descriptor, strict=True)
    )


def _native_rate_pair(temperature_k: float, forward_ev: float, reverse_ev: float) -> tuple[float, float]:
    return eyring_pair(
        _CATMAP_031_KB_EV_K * temperature_k * elementary_charge, forward_ev, reverse_ev,
        planck_j_s=_CATMAP_031_H_EV_S * elementary_charge,
    )


def _compare_reference(
    export: CatMapExportInput, point: CatMapCoveragePoint, comparison: CatMapComparison, source_version: str,
) -> dict[str, object]:
    net = comparison.network
    if any(
        name.casefold() in {"voltage", "potential", "potential_v", "ph", "electrochemical_potential"}
        for name in export.descriptor_names
    ):
        return dict(status="unsupported_network", reason="electrochemical_descriptor_requires_conditioned_network")
    if not _reference_conditions_match(export):
        return dict(status="condition_mismatch", reason="reference_descriptor_temperature_or_pressure")
    reference = export.rate_reference
    if reference and (
        source_version != "0.3.1"
        or net.steps[0].method_profile != reference.method_profile
        or net.steps[0].reference_state != reference.reference_state
    ):
        return dict(status="condition_mismatch", reason="catmap_rate_version_method_or_reference_state")
    if not export.gas_partial_pressures_bar:
        return dict(status="gas_pressure_context_missing")
    if (
        list(net.pools.values()) != [1.0]
        or net.film_boundary
        or net.lateral_interactions
        or any(step.coverage_barrier for step in net.steps)
        or any(
            row.charge or (row.sites and list(row.sites.values()) != [1])
            for row in net.species.values()
        )
    ):
        return dict(status="unsupported_network", reason="requires_neutral_fixed_monodentate_pool")
    weights, reservoir, left, right, rates = _compile(net)
    if (
        set(net.species) != set(export.species_names)
        or net.steps[0].temperature_k != export.temperature_k
        or set(reservoir) != export.gas_partial_pressures_bar.keys()
        or any(
            net.species[name].pressure_bar != pressure
            or net.species[name].standard_pressure_bar != 1.0
            for name, pressure in export.gas_partial_pressures_bar.items()
        )
        or not point.coverage.keys() <= net.initial.keys()
    ):
        return dict(
            status="condition_mismatch", reason="species_temperature_pressure_or_standard_state"
        )
    reference_steps = {step.id: step for step in export.steps}
    if reference_steps.keys() != {row["ts"] for row in rates} or any(
        any(
            row[side] != getattr(reference_steps[row["ts"]], side)
            for side in ("reactants", "products")
        )
        or any(
            not math.isclose(
                row[field], getattr(reference_steps[row["ts"]], field), rel_tol=0, abs_tol=1e-10
            )
            for field in ("forward_barrier_ev", "reverse_barrier_ev")
        )
        for row in rates
    ):
        return dict(status="condition_mismatch", reason="stoichiometry_or_reference_barriers")
    missing = net.initial.keys() - point.coverage.keys()
    total = math.fsum(point.coverage.values())
    if len(missing) > 1 or total > 1.0 + 1e-10 or (not missing and abs(total - 1) > 1e-10):
        return dict(status="external_site_inventory_unresolved", declared_coverage_sum=total)
    external_state = point.coverage | dict.fromkeys(missing, max(1.0 - total, 0.0))
    activity = np.array([*(external_state[name] for name in net.initial), *reservoir.values()])
    diagnostics = {}
    with np.errstate(over="raise", invalid="raise"):
        reactants = np.prod(activity**left, axis=1)
        products = np.prod(activity**right, axis=1)
        forward = np.array([row["forward_s_inv"] for row in rates]) * reactants
        reverse = np.array([row["reverse_s_inv"] for row in rates]) * products
        stoich = (right - left).T
        surface_stoich = stoich[: len(net.initial)]
        if reference:
            # Keep the SI residual visible. Never fit a temperature or adjust
            # activation energies to make a caller-supplied coverage stationary.
            diagnostics = dict(
                rate_convention=reference.convention,
                boltzmann_ev_per_k=_CATMAP_031_KB_EV_K,
                planck_ev_s=_CATMAP_031_H_EV_S,
                si_external_residual_s_inv=float(np.max(np.abs(surface_stoich @ (forward - reverse)))),
                residual_tolerance_s_inv=net.residual_tolerance_s_inv,
            )
            observed = point.native_rates_s_inv
            if observed is None or observed.keys() != reference_steps.keys():
                return dict(status="native_rate_evidence_incomplete", **diagnostics)
            for index, rate in enumerate(rates):
                pair = observed[rate["ts"]]
                kf, kr = _native_rate_pair(
                    export.temperature_k, rate["forward_barrier_ev"], rate["reverse_barrier_ev"]
                )
                if (not math.isclose(pair.forward, kf, rel_tol=1e-9, abs_tol=0)
                        or not math.isclose(pair.reverse, kr, rel_tol=1e-9, abs_tol=0)):
                    return dict(
                        status="native_rate_mismatch", step=rate["ts"],
                        expected_s_inv=dict(forward=kf, reverse=kr), **diagnostics,
                    )
                # Integrate reconstructed rates, never the submitted measurements.
                rate.update(forward_s_inv=kf, reverse_s_inv=kr)
                forward[index] = kf * reactants[index]
                reverse[index] = kr * products[index]
        external_residual = float(np.max(np.abs(surface_stoich @ (forward - reverse))))
        resolution = float(np.max(np.spacing(np.abs(surface_stoich) @ (forward + reverse)))) * len(
            rates
        )
        gas_stoich = stoich[len(net.initial) :]
        gas_flux = gas_stoich @ (forward - reverse)
        gas_floor = np.spacing(np.abs(gas_stoich) @ (forward + reverse)) * len(rates)
    if max(external_residual, resolution) > net.residual_tolerance_s_inv:
        return dict(
            status="external_steady_state_unresolved",
            residual_s_inv=external_residual,
            residual_resolution_s_inv=resolution,
            **diagnostics,
        )
    solved = _integrate_open_network(net, (weights, reservoir, left, right, rates))
    if solved["steady_window"] != "within_tolerance":
        return dict(
            status="internal_steady_window_unresolved", residual_s_inv=solved["residual_s_inv"], **diagnostics
        )
    coverage = solved["coverage"]
    production = solved["reservoir_production_per_site_s"]
    gas_resolution = solved["flux_resolution_per_site_s"]
    if not isinstance(coverage, dict) or not isinstance(production, dict) or not isinstance(gas_resolution, dict):
        raise ValueError("catmap_comparison_requires_open_coverage_and_resolved_gas_rates")
    coverage_delta = {n: value - coverage[n] for n, value in point.coverage.items()}
    # An inert population or a second stationary branch can change turnover
    # while leaving both surface residuals below tolerance. Check the signed
    # gas flux at the supplied state as well as at the integrated endpoint.
    flux_delta = state_delta = None
    discrepancy = {}
    flow_status = "not_supplied"
    if point.net_gas_flux_per_site_s is not None:
        flux_delta = {}
        state_delta = {}
        flow_status = "within_tolerance"
        for name, flux, floor in zip(reservoir, gas_flux.tolist(), gas_floor.tolist(), strict=True):
            value = point.net_gas_flux_per_site_s[name]
            flux_delta[name] = value - production[name]
            state_delta[name] = value - flux
            discrepancy[name] = max(
                abs(flux_delta[name]), abs(state_delta[name]), floor,
                gas_resolution[name],
            )
            if discrepancy[name] > comparison.flux_tolerance_per_site_s:
                flow_status = "unresolved_or_disagrees"
    return dict(
        status="compared",
        descriptor=point.descriptor,
        coverage_external_minus_internal=coverage_delta,
        inferred_coverage={name: external_state[name] for name in missing},
        net_gas_flux_external_minus_internal_per_site_s=flux_delta,
        net_gas_flux_external_minus_at_supplied_coverage_per_site_s=state_delta,
        flow_status=flow_status,
        flux_discrepancy_floor_per_site_s=discrepancy,
        flux_tolerance_per_site_s=comparison.flux_tolerance_per_site_s,
        internal_residual_s_inv=solved["residual_s_inv"],
        external_residual_s_inv=external_residual,
        external_residual_resolution_s_inv=resolution,
        **diagnostics,
    )
