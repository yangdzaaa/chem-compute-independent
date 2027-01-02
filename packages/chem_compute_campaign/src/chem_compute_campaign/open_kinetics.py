"""Reversible mean-field kinetics with amounts per reference site."""

import math
from typing import Annotated, Any, Literal

import numpy as np
from ase.data import atomic_numbers
from ase.formula import Formula
from numpy.typing import NDArray
from pydantic import Field, field_validator
from scipy.constants import Boltzmann, elementary_charge
from scipy.integrate import solve_ivp

from .bridge_md_elapsed import MDClockOffset, native_boundaries
from .joint_exposure import Exposure, propagate
from .kinetic_handoff import Input, Name, eyring_pair

Positive = Annotated[float, Field(gt=0)]
Amount = Annotated[float, Field(ge=0)]
Count = Annotated[int, Field(gt=0, le=128)]
_TRANSIENT_ATOL = 1e-13
_TRANSIENT_RTOL = 1e-10


def _check_barrier_step(barrier_ev, shift_ev, temperature_k):
    """Both saddles must move and the Eyring log-rate change must be resolvable."""
    if (
        barrier_ev + shift_ev == barrier_ev
        or barrier_ev - shift_ev == barrier_ev
        or shift_ev <= _TRANSIENT_RTOL * (Boltzmann * temperature_k / elementary_charge)
    ):
        raise ValueError("barrier_step_below_numerical_resolution")


class Context(Input):
    temperature_k: Positive
    method_profile: Name
    reference_state: Name
    unit: Literal["eV"]


class Concentration(Input):
    concentration_mol_L: Amount
    standard_concentration_mol_L: Positive
    evidence: Name


class Species(Context):
    formula: str
    charge: int
    sites: dict[Name, Count]
    g_ev: float
    evidence: Name
    activity: Amount | None = None
    pressure_bar: Amount | None = None
    standard_pressure_bar: Positive | None = None
    ideal_solution: Concentration | None = None

    def reservoir(self):
        reservoir_values = (
            self.activity,
            self.pressure_bar,
            self.standard_pressure_bar,
            self.ideal_solution,
        )
        if self.sites:
            if any(x is not None for x in reservoir_values):
                raise ValueError("surface_activity_must_be_dynamic")
            return None
        if self.ideal_solution is not None:
            if any(x is not None for x in reservoir_values[:3]):
                raise ValueError("ideal_solution_activity_requires_exclusive_concentration")
            model = self.ideal_solution
            ratio = model.concentration_mol_L / model.standard_concentration_mol_L
            if not math.isfinite(ratio) or (model.concentration_mol_L > 0 and ratio == 0):
                raise ValueError("ideal_solution_activity_out_of_range")
            return ratio
        if (
            self.activity is not None
            and self.pressure_bar is None
            and self.standard_pressure_bar is None
        ):
            return self.activity
        if (
            self.activity is None
            and self.pressure_bar is not None
            and self.standard_pressure_bar is not None
        ):
            ratio = self.pressure_bar / self.standard_pressure_bar
            if not math.isfinite(ratio) or (self.pressure_bar > 0 and ratio == 0):
                raise ValueError("pressure_activity_out_of_range")
            return ratio
        raise ValueError("supply_activity_or_pressure_and_standard")


class CoverageBarrier(Input):
    reference_amount_per_site: dict[Name, Amount]
    slope_ev_per_amount: dict[Name, float] = Field(min_length=1)
    evidence: Name


class Reaction(Context):
    reactants: dict[Name, Count] = Field(min_length=1)
    products: dict[Name, Count] = Field(min_length=1)
    ts: Name
    forward_barrier_ev: Amount
    imaginary_modes: Literal[1]
    connectivity_evidence: Name
    coverage_barrier: CoverageBarrier | None = None

    @field_validator("imaginary_modes", mode="before")
    @classmethod
    def integer_mode_count(cls, value):
        if type(value) is not int:
            raise ValueError("imaginary_modes_requires_integer_count")
        return value


class LateralInteractions(Input):
    model: Literal["quadratic_mean_field"]
    interactions_ev_per_amount: dict[Name, dict[Name, float]] = Field(min_length=1)
    evidence: Name


class FilmBoundary(Input):
    initial_activity: Amount
    exchange_s_inv: Amount
    amount_per_site_per_activity: Positive
    evidence: Name


class OpenNetworkContext(Input):
    model: Literal["open"]
    pools: dict[Name, Positive] = Field(min_length=1)
    species: dict[Name, Species] = Field(min_length=1, max_length=128)
    steps: list[Reaction] = Field(min_length=1, max_length=256)
    initial: dict[Name, Amount]
    residual_tolerance_s_inv: Positive
    lateral_interactions: LateralInteractions | None = None
    film_boundary: dict[Name, FilmBoundary] | None = Field(default=None, min_length=1)


class OpenNetwork(OpenNetworkContext):
    time_s: Positive
    sample_times_s: list[Amount] = Field(default_factory=list, max_length=1000)


def resolved_open_network(
    prediction: dict[str, Any], *, preserve_pressures: bool = False,
) -> dict[str, Any]:
    """Recover the exact state energies, barriers and fixed activities used by the solver."""
    if prediction.get("type") != "open_mass_action":
        raise ValueError("resolved_open_network_requires_single_condition_prediction")
    if prediction.get("lateral_interactions") or prediction.get("film_boundary"):
        raise ValueError("dynamic_interactions_or_film_require_explicit_downstream_rate_model")
    species = dict(prediction["species"])
    for name, activity in prediction["reservoir_activities"].items():
        if preserve_pressures:
            gas = species[name]
            if gas.get("pressure_bar") is None or gas.get("standard_pressure_bar") is None:
                raise ValueError("cantera_mapping_requires_explicit_ideal_gas_pressure_and_standard")
            if gas["pressure_bar"] / gas["standard_pressure_bar"] != activity:
                raise ValueError("cantera_pressure_activity_mismatch")
            continue
        if species[name].get("ideal_solution") is None:
            species[name] = dict(
                species[name],
                activity=activity,
                pressure_bar=None,
                standard_pressure_bar=None,
            )
    return dict(
        model="open",
        pools=prediction["pools"],
        species=species,
        initial=prediction["initial"],
        time_s=prediction["time_s"],
        sample_times_s=[row["time_s"] for row in prediction["history"]],
        residual_tolerance_s_inv=prediction["residual_tolerance_s_inv"],
        steps=[{key: row[key] for key in Reaction.model_fields} for row in prediction["rates"]],
    )


def net_product_selectivity(
    production: dict[str, float], products: list[str], resolution: dict[str, float],
) -> dict[str, Any]:
    """Use the sum of the listed molar net production rates as the denominator."""
    rates = {name: production[name] for name in products}
    total = math.fsum(rates.values())
    floor = math.fsum(resolution[name] for name in products)
    if any(rate < 0 for rate in rates.values()):
        status = "negative_net_product"
    elif total <= floor:
        status = "unresolved_denominator"
    else:
        status = "resolved"
    return {
        "status": status,
        "denominator_per_site_s": total,
        "values": {name: rate / total for name, rate in rates.items()}
        if status == "resolved"
        else None,
    }


def window_production(prediction, start):
    end = prediction["time_s"]
    amounts = prediction["yield_per_site"]
    if not 0 <= start < end:
        raise ValueError("invalid_production_window")
    initial = dict.fromkeys(amounts, 0.0)
    if start:
        rows = [row["yield_per_site"] for row in prediction["history"] if row["time_s"] == start]
        if len(rows) != 1:
            raise ValueError("spatial_bridge_requires_MKM_sample_at_window_start")
        initial = rows[0]
    span = end - start
    production = {name: (value - initial[name]) / span for name, value in amounts.items()}
    # A late window can subtract nearly equal large cumulative amounts.
    resolution = {
        name: max(
            prediction["flux_resolution_per_site_s"][name],
            (math.ulp(value) + math.ulp(initial[name])) / span,
        )
        for name, value in amounts.items()
    }
    return production, resolution


def _kinetic_composition(formula: str) -> dict[str, int]:
    """Count D separately from H for isotope balance, without changing supplied energetics."""
    counts = Formula(formula).count() if formula else {}
    # Match ASE strict validation except for Cantera's deuterium token.
    for symbol in counts:
        if symbol != "D" and symbol not in atomic_numbers:
            raise ValueError(f"Unknown chemical symbol: {symbol}")
    return counts


def _species_inventory(name, species, *, surface):
    """A vacancy or charge carrier may have no atoms. A neutral reservoir may not."""
    counts = _kinetic_composition(species.formula)
    if (species.formula and (not counts or min(counts.values()) <= 0)) or (
        not counts and not surface and not species.charge
    ):
        raise ValueError(f"invalid_formula:{name}")
    return {**counts, "charge": species.charge}


def _compile(net, *, allow_dynamic=False):
    if not allow_dynamic and (net.lateral_interactions or net.film_boundary):
        raise ValueError("dynamic_interactions_or_film_require_explicit_downstream_rate_model")
    names = list(net.species)
    active = list(net.initial)
    context = net.steps[0].model_dump(include=set(Context.model_fields))
    external = {}
    elements = {}
    for name, s in net.species.items():
        if s.model_dump(include=set(Context.model_fields)) != context:
            raise ValueError(f"inconsistent_standard_state:{name}")
        if not s.sites.keys() <= net.pools.keys():
            raise ValueError(f"unknown_site_pool:{name}")
        activity = s.reservoir()
        if activity is not None:
            external[name] = activity
        elements[name] = _species_inventory(name, s, surface=bool(s.sites))
    if not active or not external or set(active) != set(names) - external.keys():
        raise ValueError("surface_and_reservoir_partition")
    if len({s.ts for s in net.steps}) != len(net.steps):
        raise ValueError("duplicate_transition_state")
    channels = set()
    for step in net.steps:
        sides = frozenset(tuple(sorted(x.items())) for x in (step.reactants, step.products))
        key = (sides, step.connectivity_evidence)
        if key in channels:
            raise ValueError("duplicate_reversible_channel")
        channels.add(key)
    order = active + list(external)
    weights = np.array([[net.species[n].sites.get(p, 0) for n in active] for p in net.pools])
    left = np.array([[s.reactants.get(n, 0) for n in order] for s in net.steps])
    right = np.array([[s.products.get(n, 0) for n in order] for s in net.steps])
    nu = right - left
    rates = []
    for step, row in zip(net.steps, nu, strict=True):
        if step.model_dump(include=set(Context.model_fields)) != context:
            raise ValueError(f"inconsistent_barrier_context:{step.ts}")
        if (step.reactants.keys() | step.products.keys()) - net.species.keys():
            raise ValueError(f"undeclared_species:{step.ts}")
        if not row[: len(active)].any() or (weights @ row[: len(active)]).any():
            raise ValueError(f"site_balance_failure:{step.ts}")
        balance = {}
        for n, v in zip(order, row.tolist(), strict=True):
            for key, count in elements[n].items():
                balance[key] = balance.get(key, 0) + v * count
        if any(balance.values()):
            raise ValueError(f"atom_or_charge_balance_failure:{step.ts}")
        delta = math.fsum(v * net.species[n].g_ev for n, v in zip(order, row.tolist(), strict=True))
        reverse = step.forward_barrier_ev - delta
        kf, kr = eyring_pair(Boltzmann * step.temperature_k, step.forward_barrier_ev, reverse)
        rates.append(
            {
                **step.model_dump(),
                "reaction_ev": delta,
                "reverse_barrier_ev": reverse,
                "forward_s_inv": kf,
                "reverse_s_inv": kr,
            }
        )
    if not nu[:, len(active) :].any():
        raise ValueError("no_reservoir_exchange")
    return weights, external, left, right, rates


def _lateral_matrix(net, names):
    matrix = np.zeros((len(names), len(names)))
    index = {name: i for i, name in enumerate(names)}
    for name, row in net.lateral_interactions.interactions_ev_per_amount.items():
        if name not in index or not row or row.keys() - index.keys():
            raise ValueError("lateral_interactions_require_dynamic_surface_species")
        for other, value in row.items():
            matrix[index[name], index[other]] = value
    if not np.array_equal(matrix, matrix.T):
        raise ValueError("lateral_interactions_require_symmetric_free_energy_matrix")
    return matrix


def _integrated_balance(net, names, final, initial):
    """Audit the numerical change after the declared reactions' exact balance checks."""
    volumes = {}
    for name, value, start in zip(names, final, initial, strict=True):
        species = net.species[name]
        inventory = _species_inventory(name, species, surface=bool(species.sites))
        for key, count in inventory.items():
            if count:
                volumes.setdefault(key, []).append(count * (value - start))
    closure = {key: math.fsum(values) for key, values in volumes.items()}
    if any(
        abs(error) > 1e-11 + 1e-8 * math.fsum(abs(value) for value in volumes[key])
        for key, error in closure.items()
    ):
        raise ValueError("integrated_element_or_charge_balance_failure")
    return {
        "elements_per_site": {k: v for k, v in closure.items() if k != "charge"},
        "charge_e_per_site": closure.get("charge", 0.0),
    }


class ActivityCoefficient(Input):
    gamma: Positive
    range_mol_L: list[Amount] = Field(min_length=2, max_length=2)
    evidence: Name


class MDSupportWindow(Input):
    time_ps: list[float] = Field(min_length=2, max_length=2)
    max_sample_gap_ps: Positive
    evidence: Name
    clock_offsets: list[MDClockOffset] = Field(default_factory=list, max_length=64)

    def native_windows(self, seeds):
        return native_boundaries(self.time_ps, seeds, self.clock_offsets)


class LocalActivity(Input):
    exposure: Exposure | None = None
    model: Literal["ideal_dilute", "constant_activity_coefficient"]
    activity_coefficients: dict[Literal["C", "N"], ActivityCoefficient] | None = None
    standard_mol_L: Positive
    max_mol_L: Positive
    applicability: Name
    reference_state: Name
    bin_nm: list[float] = Field(min_length=2, max_length=2)
    markers: dict[Literal["C", "N"], Name] = Field(min_length=2)
    identity_ref: Name
    independent_blocks_ref: Name | None = None
    replica_groups: list[list[int]] | None = None
    independent_groups_ref: Name | None = None
    weighting: Literal["sampled_frames", "elapsed_time"] = "sampled_frames"
    support_window: MDSupportWindow | None = None
    verify_marker_molecules: bool = False
    retain_paired_replays: bool = False
    products: list[Name] = Field(min_length=2)
    activity_scenarios: dict[Name, dict[Literal["C", "N"], ActivityCoefficient]] = Field(
        default_factory=dict, max_length=8
    )

    def checked(self):
        if (
            self.reference_state == "solution-1M" and self.standard_mol_L != 1.0
        ) or self.reference_state in {"gas-1atm", "gas-1bar"}:
            raise ValueError("MD_molar_activity_requires_matching_concentration_standard")
        if self.support_window and (
            self.weighting != "elapsed_time"
            or self.exposure
            or not self.support_window.time_ps[0] < self.support_window.time_ps[1]
        ):
            raise ValueError("MD_support_window_requires_ordered_elapsed_time")
        if self.retain_paired_replays and (self.support_window is None or self.exposure):
            raise ValueError("paired_MD_replays_require_static_common_window")
        if self.activity_scenarios and (
            self.exposure or self.reference_state != "solution-1M" or self.standard_mol_L != 1.0
        ):
            raise ValueError("activity_scenarios_require_static_solution_1M_profile")
        for scenario in self.activity_scenarios.values():
            if scenario.keys() != self.markers.keys() or any(
                low >= high for low, high in (term.range_mol_L for term in scenario.values())
            ):
                raise ValueError("activity_scenario_requires_both_markers_and_ranges")
        if self.independent_groups_ref and self.replica_groups is None:
            raise ValueError("independent_groups_ref_requires_replica_groups")
        if self.replica_groups is not None and (self.exposure or self.independent_blocks_ref):
            raise ValueError("choose_one_sampling_group_definition")
        if self.model == "ideal_dilute":
            if self.activity_coefficients is not None:
                raise ValueError("ideal_activity_cannot_supply_coefficients")
        elif (
            self.reference_state != "solution-1M"
            or self.standard_mol_L != 1.0
            or set(self.activity_coefficients or {}) != set(self.markers)
            or any(
                low >= high
                for low, high in (row.range_mol_L for row in self.activity_coefficients.values())
            )
        ):
            raise ValueError("nonideal_activity_requires_coefficients_ranges_and_solution_1M")
        return self

    def check_range(self, label, low, high):
        if high > self.max_mol_L:
            raise ValueError("outside_declared_dilute_range")
        if self.activity_coefficients is not None:
            lower, upper = self.activity_coefficients[label].range_mol_L
            if low < lower or high > upper:
                raise ValueError(f"outside_activity_coefficient_range:{label}")

    def activity(self, label, concentration):
        self.check_range(label, concentration, concentration)
        gamma = (
            1.0 if self.activity_coefficients is None else self.activity_coefficients[label].gamma
        )
        return gamma * concentration / self.standard_mol_L


def _replica_groups(source, cfg, multi):
    if cfg.replica_groups is None:
        return None
    if not multi or source.get("independent_replicas_ref"):
        raise ValueError("grouped_MD_requires_independence_at_group_level_only")
    seeds = [replica["seed"] for replica in source["replicas"]]
    groups = cfg.replica_groups
    if (
        not groups
        or not all(groups)
        or sorted(seed for group in groups for seed in group) != sorted(seeds)
    ):
        raise ValueError("replica_groups_must_partition_seeds")
    return [[seeds.index(seed) for seed in group] for group in groups]


def _group_means(samples, groups):
    return np.asarray([samples[group].mean(0) for group in groups])


def _joint_exposure_uncertainty(source, cfg, layer, elapsed=None, groups=None):
    replicas = source["joint_blocks"]
    multi = len(replicas) > 1
    independent = source.get("independent_replicas_ref") if multi else cfg.independent_blocks_ref
    unit = "replica" if multi else "block"
    if any(run.get("elapsed") and not run["coordinates_verified"] for run in replicas):
        return dict(status="insufficient_evidence", reason="elapsed_coordinates_incomplete")

    def vector(rows):
        frames = sum(row["frames"] for row in rows)
        fields = ("C_mean_mol_L", "N_mean_mol_L", "CN_mean_product_mol_L2")
        moments = [
            math.fsum(row[k][layer] * row["frames"] for row in rows) / frames for k in fields
        ]
        return [*moments, sum(row["joint_occupied_frames"][layer] for row in rows) / frames]

    if elapsed is not None:
        rows = [values.mean(0) for values in elapsed] if multi else elapsed[0]
    else:
        rows = (
            [vector(run["moments"]) for run in replicas]
            if multi
            else [vector([row]) for row in replicas[0]["moments"]]
        )
    samples = np.asarray(rows)
    if groups is not None:
        samples = _group_means(samples, groups)
        unit = "group"
        independent = cfg.independent_groups_ref
    size = len(samples)
    if elapsed is not None and not multi and replicas[0]["elapsed_blocks_share_samples"]:
        return dict(
            status="insufficient_evidence",
            unit=unit,
            units=size,
            reason="elapsed_blocks_share_samples",
        )
    if not independent or size < 3 or np.any((samples[:, :2] > 0).sum(axis=0) < 2):
        return dict(status="insufficient_evidence", unit=unit, units=size)
    c, n, product, _ = samples.T

    def covariance(mask):
        # Cross-unit products avoid the within-block correlation of estimated marginals.
        x, y, xy = c[mask], n[mask], product[mask]
        count = len(x)
        return float(xy.mean() - (x.sum() * y.sum() - x @ y) / (count * (count - 1)))

    all_rows = np.ones(size, dtype=bool)
    estimates = [covariance(np.arange(size) != i) for i in range(size)]
    return dict(
        status=f"paired_delete_one_{unit}",
        unit=unit,
        units=size,
        assessment_ref=independent,
        occupied_fraction_sem=float(np.std(samples[:, -1], ddof=1) / np.sqrt(size)),
        covariance_mol_L2=covariance(all_rows),
        covariance_sem_mol_L2=float(np.std(estimates) * np.sqrt(size - 1)),
    )


def _scenario_output(result, config):
    return dict(
        activities={name: result["reservoir_activities"][name] for name in config.markers.values()},
        step_net_flux_per_site_s={
            step["ts"]: step["net_flux_per_site_s"] for step in result["rates"]
        },
        product_flux_per_site_s={
            name: result["reservoir_production_per_site_s"][name] for name in config.products
        },
        selectivity=result["selectivity"],
    )


def _profile_transient(data):
    from .md_profile import checked_runs

    cfg = LocalActivity.model_validate(data["local_activity"]).checked()
    analysis = data["md_analysis"]
    streamed = "stream_request" in analysis
    elapsed = None
    aligned = None
    if streamed and "mlp_trajectory" in analysis:
        raise ValueError("MLP_trajectory_requires_complete_profile_coordinates")
    if streamed and cfg.exposure:
        raise ValueError("exposure_windows_require_complete_coordinates")
    if cfg.weighting == "elapsed_time" and streamed:
        raise ValueError("elapsed_profile_requires_full_MD_analysis")
    if streamed:
        from .stream_density import stream_density

        values, source = stream_density(analysis, cfg)
        temperature = analysis["temperature_k"]
        multi = len(source["replicas"]) > 1
    else:
        runs, source = checked_runs(
            analysis,
            allow_partial_elapsed=cfg.weighting == "sampled_frames" and not cfg.exposure,
            retain_elapsed_frames=cfg.support_window is not None,
        )
        md = runs[0]
        temperature = md.temperature_k
        multi = len(runs) > 1
    if streamed and cfg.replica_groups is not None:
        raise ValueError("replica_groups_require_full_MD_analysis")
    if cfg.verify_marker_molecules and (
        streamed
        or not source.get("input_identity_checked")
        or any(len(run.result.snapshots) != run.result.frames for run in runs)
    ):
        raise ValueError("MD_marker_verification_requires_full_bound_coordinates")
    groups = _replica_groups(source, cfg, multi)
    if cfg.retain_paired_replays and not multi:
        raise ValueError("paired_MD_replays_require_multiple_replicas")
    raw = {
        k: v
        for k, v in data.items()
        if k not in {"md_analysis", "local_activity", "sensitivity_ev"}
    }
    net = OpenNetwork.model_validate(raw)
    if len(set(cfg.markers.values())) != 2 or len(set(cfg.products)) != len(cfg.products):
        raise ValueError("duplicate_marker_or_product")
    edges = analysis["result"]["edges_nm"]
    bins = [i for i in range(len(edges) - 1) if edges[i : i + 2] == cfg.bin_nm]
    if len(bins) != 1:
        raise ValueError("select_one_exact_md_bin_nm")
    if cfg.weighting == "elapsed_time" and not cfg.exposure:
        if any(run.elapsed_blocks is None for run in runs):
            raise ValueError("elapsed_profile_requires_verified_joint_windows")
        elapsed = [run.elapsed_blocks[:, :, bins[0]] for run in runs]
        if cfg.support_window:
            window = cfg.support_window
            aligned = [
                run.elapsed_window(bins[0], native, window.max_sample_gap_ps)
                for run, native in zip(
                    runs, window.native_windows([run.result.seed for run in runs]), strict=True
                )
            ]
            elapsed = [row["moments"] for row in aligned]
    scenarios = {
        name: cfg.model_copy(
            update={
                "model": "constant_activity_coefficient",
                "activity_coefficients": coefficients,
            }
        )
        for name, coefficients in cfg.activity_scenarios.items()
    }
    columns = []
    marker_identity = {}
    for label, key in cfg.markers.items():
        s = net.species[key]
        if (
            s.temperature_k != temperature
            or s.reference_state != cfg.reference_state
            or s.sites
            or any(
                v is not None
                for v in (s.activity, s.pressure_bar, s.standard_pressure_bar, s.ideal_solution)
            )
            or Formula(s.formula, strict=True).count().get(label) != 1
        ):
            raise ValueError(f"incompatible_marker_or_standard:{key}")
        if cfg.verify_marker_molecules:
            marker_identity[key] = [
                dict(
                    seed=run.result.seed,
                    formula=s.formula,
                    **run.marker_molecules(
                        label, Formula(s.formula, strict=True).count(), s.charge
                    ),
                )
                for run in runs
            ]
        if streamed:
            for run in source["replicas"]:
                cfg.check_range(label, *run["block_bounds_mol_L"][label])
                for scenario in scenarios.values():
                    scenario.check_range(label, *run["block_bounds_mol_L"][label])
            columns.append(values[:, ("C", "N").index(label)])
            continue
        if elapsed is not None:
            samples = [row[:, "CN".index(label)] for row in elapsed]
        else:
            samples = [
                np.asarray(getattr(run.result, label).block_means_mol_L)[:, bins[0]] for run in runs
            ]
        if not cfg.exposure:
            for row in samples:
                cfg.check_range(label, row.min(), row.max())
                for scenario in scenarios.values():
                    scenario.check_range(label, row.min(), row.max())
        columns.append([row.mean() for row in samples] if multi else samples[0])
    blocks = np.column_stack(columns)
    if groups is not None:
        blocks = _group_means(blocks, groups)
    if set(cfg.products) & set(cfg.markers.values()) or any(
        net.species[k].sites for k in cfg.products
    ):
        raise ValueError("expected_distinct_external_products")

    if cfg.exposure:
        if "sensitivity_ev" in data or net.sample_times_s:
            raise ValueError("use_exposure_windows_without_static_sensitivity")
        if any(len(run.result.snapshots) != run.result.frames for run in runs):
            raise ValueError("exposure_windows_require_complete_coordinates")
        if cfg.exposure.paired_covariance and len(cfg.products) > 32:
            raise ValueError("paired_local_exposure_requires_at_most_32_products")
        prediction = propagate(
            runs, source, cfg, net, open_transient, net_product_selectivity, _TRANSIENT_ATOL
        )
        if marker_identity:
            prediction["marker_molecule_identity"] = marker_identity
        return prediction

    def evaluate(mean, index=None, shift=0.0, *, activity=cfg):
        request = net.model_dump()
        if index is not None:
            request["steps"][index]["forward_barrier_ev"] += shift
        for (label, key), concentration in zip(cfg.markers.items(), mean, strict=True):
            request["species"][key]["activity"] = activity.activity(label, float(concentration))
        out = open_transient(request)
        selection = net_product_selectivity(
            out["reservoir_production_per_site_s"], cfg.products, out["flux_resolution_per_site_s"]
        )
        out["selectivity"] = selection["values"]
        out["selectivity_evidence"] = selection
        return out

    mean = blocks.mean(axis=0)
    result = evaluate(mean)
    if scenarios:
        result["activity_scenarios"] = dict(
            predictions={
                name: _scenario_output(evaluate(mean, activity=scenario), cfg)
                for name, scenario in scenarios.items()
            },
            covariance=None,
        )
    if "sensitivity_ev" in data:
        shifts = data["sensitivity_ev"]
        if not isinstance(shifts, dict) or not shifts:
            raise ValueError("provide_barrier_perturbations_ev")
        result["sensitivity"] = {}
        indices = {step.ts: i for i, step in enumerate(net.steps)}
        for ts, h in shifts.items():
            if type(h) not in (float, int) or not math.isfinite(h) or h <= 0:
                raise ValueError("positive_perturbation_required")
            if ts not in indices:
                raise ValueError("unknown_sensitivity_transition_state")
            idx = indices[ts]
            step = net.steps[idx]
            entry = {"step_ev": h, "held_fixed": "state_free_energies_and_activities"}
            try:
                _check_barrier_step(step.forward_barrier_ev, h, step.temperature_k)
            except ValueError as exc:
                result["sensitivity"][ts] = dict(entry, status="unresolved", reason=str(exc))
                continue
            low, high = evaluate(mean, idx, -h), evaluate(mean, idx, h)
            for field in ("yield_per_site", "selectivity", "reservoir_production_per_site_s"):
                if result[field] and low[field] and high[field]:
                    entry[field + "_per_ev"] = {
                        k: (high[field][k] - low[field][k]) / (2 * h) for k in cfg.products
                    }
            result["sensitivity"][ts] = entry
    result.update(
        md_source=source,
        local_activity=cfg.model_dump(exclude={"retain_paired_replays"}),
        selectivity_basis="molar_net_production_of_listed_products",
    )
    if marker_identity:
        result["marker_molecule_identity"] = marker_identity
    if source.get("joint_blocks"):
        layer = bins[0]
        pairs = []
        for i, replica in enumerate(source["joint_blocks"]):
            rows = replica["moments"]
            count = sum(row["frames"] for row in rows)
            averages = {
                key: math.fsum(row[key][layer] * row["frames"] for row in rows) / count
                for key in ("C_mean_mol_L", "N_mean_mol_L", "CN_mean_product_mol_L2")
            }
            occupied = sum(row["joint_occupied_frames"][layer] for row in rows) / count
            if elapsed is not None:
                c, n, product, occupied = elapsed[i].mean(0).tolist()
                averages = dict(C_mean_mol_L=c, N_mean_mol_L=n, CN_mean_product_mol_L2=product)
            pairs.append(
                dict(
                    seed=replica["seed"],
                    frames=count,
                    coordinates_verified=replica["coordinates_verified"],
                    occupied_fraction=occupied,
                    covariance_mol_L2=averages["CN_mean_product_mol_L2"]
                    - averages["C_mean_mol_L"] * averages["N_mean_mol_L"],
                    **averages,
                )
            )
            if elapsed is not None:
                observation = replica["elapsed"]
                pairs[-1]["elapsed_evidence"] = dict(
                    verification=observation["verification"],
                    charge=observation["charge"],
                    residence=replica["residence"][layer],
                )
                if aligned is not None:
                    pairs[-1]["elapsed_evidence"].update(
                        window_ps=cfg.support_window.time_ps,
                        native_window_ps=aligned[i]["native_window_ps"],
                        residence=aligned[i]["residence"],
                        charge=dict(
                            observation["charge"],
                            mean_density_e_nm3=float(aligned[i]["charge"].item()),
                        )
                        if "charge" in aligned[i]
                        else dict(
                            status="unavailable_for_aligned_window",
                            source_status=observation["charge"]["status"],
                            source_ref=observation["charge"].get("source_ref"),
                        ),
                    )
        result["joint_exposure_observation"] = dict(
            bin_nm=cfg.bin_nm,
            weighting="equal_group" if groups is not None else "equal_replica",
            replicas=pairs,
            occupied_fraction=float(
                (
                    np.mean(
                        [
                            np.mean([pairs[i]["occupied_fraction"] for i in group])
                            for group in groups
                        ]
                    )
                )
                if groups is not None
                else np.mean([row["occupied_fraction"] for row in pairs])
            ),
            activity_basis="mean_marginal_concentrations",
            temporal_weighting=cfg.weighting,
            uncertainty=_joint_exposure_uncertainty(source, cfg, layer, elapsed, groups),
        )
    n = len(blocks)
    unit = "replica" if multi or (streamed and not source["paired_blocks"]) else "block"
    independent = source["independent_replicas_ref"] if multi else cfg.independent_blocks_ref
    if groups is not None:
        unit, independent = "group", cfg.independent_groups_ref
    info = {
        "status": "insufficient_evidence",
        unit + "s": n,
        "temporal_weighting": cfg.weighting,
        "sampling_unit": unit,
        "assessment_ref": independent,
    }
    result["uncertainty"] = info
    if elapsed is not None:
        fields = ["C_marker_count", "N_marker_count", "volume_nm3", "joint_occupied_fraction"]
        geometry_rows = (
            [row["geometry"] for row in aligned]
            if aligned is not None
            else [run.elapsed_geometry(bins[0]) for run in runs]
        )
        geometric = [
            np.column_stack((row, moments[:, 3]))
            for row, moments in zip(geometry_rows, elapsed, strict=True)
        ]
        molecule_counts = (
            [row.get("molecules") for row in aligned]
            if aligned is not None
            else [run.elapsed_molecules(bins[0]) for run in runs]
        )
        if all(row is not None for row in molecule_counts):
            fields.extend(("C_bearing_molecule_count", "N_bearing_molecule_count"))
            geometric = [
                np.column_stack((row, counts))
                for row, counts in zip(geometric, molecule_counts, strict=True)
            ]
        charge = [row["elapsed"] for row in source["joint_blocks"]]
        if all(row["charge"]["status"] == "recomputed" for row in charge):
            fields.append("charge_density_e_nm3")
            densities = (
                [row["charge"] for row in aligned]
                if aligned is not None
                else [
                    [block["charge_density_e_nm3"][bins[0]] for block in evidence["blocks"]]
                    for evidence in charge
                ]
            )
            geometric = [
                np.column_stack((row, density))
                for row, density in zip(geometric, densities, strict=True)
            ]
        geometry = np.asarray([rows.mean(0) for rows in geometric]) if multi else geometric[0]
        if groups is not None:
            geometry = _group_means(geometry, groups)
        occupancy = (
            [row["conditional"] for row in aligned]
            if aligned is not None
            else [run.elapsed_conditional(bins[0]) for run in runs]
        )
        conditional = [
            np.column_stack((row, moments[:, 3]))
            for row, moments in zip(occupancy, elapsed, strict=True)
        ]
        conditional = (
            np.asarray([rows.mean(0) for rows in conditional]) if multi else conditional[0]
        )
        if groups is not None:
            conditional = _group_means(conditional, groups)
        exposure_c, exposure_n, fraction = conditional.mean(0)
        result["joint_exposure_observation"]["conditional_concentration_mol_L"] = (
            {"C": float(exposure_c / fraction), "N": float(exposure_n / fraction)}
            if fraction > 0
            else None
        )
        info["paired_observations"] = dict(
            fields=fields,
            means=geometry.mean(0).tolist(),
            observed_ranges=np.stack((geometry.min(0), geometry.max(0)), axis=-1).tolist(),
            covariance=None,
        )
    if elapsed is not None and not multi and runs[0].elapsed_blocks_share_samples:
        info["reason"] = "elapsed_blocks_share_samples"
        return result
    if any(
        row.get("elapsed") and not row["coordinates_verified"]
        for row in source.get("joint_blocks", [])
    ):
        info["reason"] = "elapsed_coordinates_incomplete"
        return result
    if not independent or n < 3 or np.any((blocks > 0).sum(axis=0) < 2):
        info["reason"] = f"need_independence_reference_three_{unit}s_two_occupied_per_marker"
        return result
    omitted_means = (blocks.sum(0) - blocks) / (n - 1)
    estimates = [evaluate(row) for row in omitted_means]
    if scenarios:
        outputs = [
            [_scenario_output(evaluate(row, activity=scenario), cfg) for row in omitted_means]
            for scenario in scenarios.values()
        ]
        fields, columns = [], []
        for name, rows in zip(scenarios, outputs, strict=True):
            for metric, values in rows[0].items():
                if values is None or any(row[metric] is None for row in rows):
                    continue
                for key in values:
                    fields.append([name, metric, key])
                    columns.append([row[metric][key] for row in rows])
        result["activity_scenarios"].update(
            covariance_fields=fields,
            covariance=(np.cov(columns, ddof=0) * (n - 1)).tolist(),
        )

    def samples(field):
        return np.asarray([[x[field][k] for k in cfg.products] for x in estimates])

    def sem(values):
        return dict(zip(cfg.products, (values.std(0) * np.sqrt(n - 1)).tolist(), strict=True))

    production = samples("reservoir_production_per_site_s")
    if elapsed is not None:
        markers = [cfg.markers[label] for label in cfg.markers]
        activities = np.asarray(
            [[value["reservoir_activities"][key] for key in markers] for value in estimates]
        )
        omitted = (geometry.sum(0) - geometry) / (n - 1)
        fields = [
            *info["paired_observations"]["fields"],
            *(f"activity:{name}" for name in markers),
            *(f"net_production_per_site_s:{name}" for name in cfg.products),
        ]
        flux = np.asarray(
            [[step["net_flux_per_site_s"] for step in value["rates"]] for value in estimates]
        )
        fields.extend(f"step_net_flux_per_site_s:{step['ts']}" for step in result["rates"])
        paired = np.column_stack((omitted, activities, production, flux))
        omitted_conditional = conditional.sum(0) - conditional
        if np.all(omitted_conditional[:, 2] > 0):
            fields.extend(("conditional_C_mol_L", "conditional_N_mol_L"))
            paired = np.column_stack(
                (paired, omitted_conditional[:, :2] / omitted_conditional[:, 2, None])
            )
        if result["selectivity"] and all(value["selectivity"] for value in estimates):
            fields.extend(f"selectivity:{name}" for name in cfg.products)
            paired = np.column_stack((paired, samples("selectivity")))
        info["paired_observations"].update(
            covariance_fields=fields,
            covariance=(np.cov(paired.T, ddof=0) * (n - 1)).tolist(),
        )
        if cfg.retain_paired_replays:
            seeds = [run.result.seed for run in runs]
            info["paired_leave_one_out"] = dict(
                fields=fields,
                omitted_seeds=cfg.replica_groups
                if groups is not None
                else [[seed] for seed in seeds],
                estimates=paired.tolist(),
            )

    info.update(
        status=f"paired_delete_one_{unit}",
        marker_order=list(cfg.markers),
        mean_covariance_mol2_L2=(np.cov(blocks.T) / n).tolist(),
        products=list(cfg.products),
        production_sem=sem(production),
        production_covariance_per_site_s_squared=(np.cov(production.T, ddof=0) * (n - 1)).tolist(),
        yield_sem=sem(samples("yield_per_site")),
        all_residuals_within_tolerance=all(
            x["residual_within_tolerance"] for x in [result, *estimates]
        ),
    )
    if result["selectivity"] and all(x["selectivity"] for x in estimates):
        selectivity = samples("selectivity")
        info["selectivity_sem"] = sem(selectivity)
        info["selectivity_covariance"] = (np.cov(selectivity.T, ddof=0) * (n - 1)).tolist()
    windows = []
    for index, row in enumerate(result["history"]):
        start = row["time_s"]
        duration = result["time_s"] - start
        if duration <= 0:
            continue
        windows.append(
            dict(
                start_s=start,
                end_s=result["time_s"],
                production_sem={
                    key: float(
                        np.std(
                            [
                                (
                                    value["yield_per_site"][key]
                                    - value["history"][index]["yield_per_site"][key]
                                )
                                / duration
                                for value in estimates
                            ]
                        )
                        * np.sqrt(n - 1)
                    )
                    for key in cfg.products
                },
            )
        )
    info["time_window_production_sem"] = [
        dict(
            start_s=0.0,
            end_s=result["time_s"],
            production_sem={
                key: value / result["time_s"] for key, value in info["yield_sem"].items()
            },
        ),
        *windows,
    ]
    return result


def _activity_product(powers):
    """Compile the constant species indices once per direction, outside the BDF loop."""
    if powers.max() == 1:
        counts = powers.sum(axis=1)
        if counts.min() >= 1 and counts.max() <= 2:
            first = powers.argmax(axis=1)
            if counts.max() == 1:
                return lambda activities: activities[first]
            last = powers.shape[1] - 1 - powers[:, ::-1].argmax(axis=1)
            if counts.min() == 2:
                return lambda activities: activities[first] * activities[last]
            pairs = np.flatnonzero(counts == 2)
            second = last[pairs]

            def mixed(activities):
                products = activities[first]
                products[pairs] *= activities[second]
                return products

            return mixed
    return lambda activities: np.prod(activities**powers, axis=1)


def _surface_amount_scale(
    capacity: np.ndarray[tuple[int], np.dtype[np.float64]],
    weights: np.ndarray[tuple[int, int], np.dtype[np.int_]],
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Limit each adsorbate by its scarcest pool and preserve the unit-site bound."""
    limits = np.divide(
        capacity[:, None], weights, where=weights > 0, out=np.ones(weights.shape)
    )
    return np.asarray(np.minimum(1.0, limits.min(axis=0)), dtype=np.float64)


def attach_neb_evidence(result: dict[str, Any], evidence: dict[str, Any]) -> None:
    """Join only the channels already direction-checked against this open network."""
    for rate in result.get("rates", []):
        if rate["ts"] in evidence:
            channel = evidence[rate["ts"]]
            rate["neb_evidence"] = channel
            rate.update(channel.get("network_entropy", {}))
            rate.update(
                channel.get(
                    "network_enthalpy",
                    dict(
                        reaction_enthalpy_kj_mol=None,
                        reaction_enthalpy_status="independent_enthalpy_evidence_unavailable",
                    ),
                )
            )
    if "strata" in result:
        result["neb_evidence"] = evidence


def open_transient(data, *, integrate_flux=False, linearize=False):
    if "condition_sweep" in data:
        from .kinetic_sweep import condition_sweep

        if integrate_flux or linearize:
            raise ValueError("condition_sweep_requires_single_condition_flux_or_stability_review")
        return condition_sweep(data, open_transient)
    if "potential_protocol" in data:
        from .kinetic_conditions import potential_protocol

        if integrate_flux or linearize:
            raise ValueError("potential_protocol_requires_segment_level_flux_or_stability_review")
        return potential_protocol(data, open_transient)
    if "molecular_thermal" in data:
        from .molecular_kinetics import bind_thermal

        request, evidence = bind_thermal(data)
        return dict(
            open_transient(request, integrate_flux=integrate_flux, linearize=linearize),
            molecular_thermal=evidence,
        )
    if "potential_response" in data:
        from .kinetic_conditions import potential_response

        if "che" in data or any("neb" in s for s in data.get("steps", [])):
            raise ValueError("potential_energy_grid_cannot_reapply_CHE_or_NEB")
        request, evidence = potential_response(data)
        return dict(
            open_transient(request, integrate_flux=integrate_flux, linearize=linearize),
            potential_response=evidence,
        )
    if "che" in data:
        from .kinetic_conditions import condition

        request, evidence = condition(data)
        return dict(
            open_transient(request, integrate_flux=integrate_flux, linearize=linearize),
            che=evidence,
        )
    if any(isinstance(s, dict) and "neb" in s for s in data.get("steps", [])):
        from .periodic_handoff import bind_neb

        request, evidence = bind_neb(data)
        result = open_transient(request, integrate_flux=integrate_flux, linearize=linearize)
        attach_neb_evidence(result, evidence)
        return result
    if "steady_review" in data:
        from .kinetic_conditions import steady_review

        return steady_review(data, open_transient)
    if "md_analysis" in data or "local_activity" in data:
        return _profile_transient(data)
    net = OpenNetwork.model_validate(data)
    return _integrate_open_network(net, integrate_flux=integrate_flux, linearize=linearize)


def _integrate_open_network(
    net: OpenNetwork,
    compiled: tuple[
        NDArray[np.int64], dict[str, float], NDArray[np.int64], NDArray[np.int64], list[dict[str, object]],
    ] | None = None,
    *, integrate_flux: bool = False, linearize: bool = False,
) -> dict[str, object]:
    """Integrate the same checked rate table used for the pointwise residual."""
    times = net.sample_times_s
    if times and (times != sorted(set(times)) or times[-1] > net.time_s):
        raise ValueError("ordered_sample_times_within_horizon_required")
    if compiled is None:
        compiled = _compile(net, allow_dynamic=True)
    weights, external, left, right, rates = compiled
    x0 = np.array(list(net.initial.values()))
    capacity = np.array(list(net.pools.values()))
    # The absolute floor must not hide an entire small, positive site pool.
    pool_scale = np.minimum(capacity, 1)
    if not np.allclose(weights @ x0, capacity, atol=1e-12 * pool_scale, rtol=1e-10):
        raise ValueError("initial_site_balance_failure")
    kf = np.array([r["forward_s_inv"] for r in rates])
    kr = np.array([r["reverse_s_inv"] for r in rates])
    stoich = (right - left).T
    fixed = np.array(list(external.values()))
    dynamic_barriers = net.lateral_interactions is not None or any(
        s.coverage_barrier is not None for s in net.steps
    )
    if dynamic_barriers:
        slopes = np.zeros((len(rates), len(x0)))
        offsets = np.zeros(len(rates))
        base_barriers = np.array(
            [
                [r["forward_barrier_ev"] for r in rates],
                [r["reverse_barrier_ev"] for r in rates],
            ]
        )
        thermal_ev = Boltzmann * net.steps[0].temperature_k / elementary_charge
        log_constants = np.log([kf, kr])
    for i, step in enumerate(net.steps):
        model = step.coverage_barrier
        if model is None:
            continue
        if (
            model.reference_amount_per_site.keys() != model.slope_ev_per_amount.keys()
            or model.slope_ev_per_amount.keys() - net.initial.keys()
        ):
            raise ValueError(f"coverage_barrier_requires_matched_surface_species:{step.ts}")
        for j, name in enumerate(net.initial):
            slopes[i, j] = model.slope_ev_per_amount.get(name, 0.0)
        reference = np.array(
            [model.reference_amount_per_site.get(name, 0.0) for name in net.initial]
        )
        if np.any(weights @ reference > capacity + 1e-12 * pool_scale):
            raise ValueError(f"coverage_barrier_reference_exceeds_site_capacity:{step.ts}")
        offsets[i] = slopes[i] @ reference

    size = len(x0)
    if dynamic_barriers:
        barrier_slopes = np.stack((slopes, slopes))
        if net.lateral_interactions is not None:
            matrix = _lateral_matrix(net, list(net.initial))
            barrier_slopes -= np.stack((left[:, :size] @ matrix, right[:, :size] @ matrix))
    film = net.film_boundary or {}
    if film.keys() - external.keys() or any(net.species[n].charge for n in film):
        raise ValueError("film_boundary_requires_neutral_reservoir_species")
    external_index = {name: i for i, name in enumerate(external)}
    film_cols = np.array([size + external_index[name] for name in film], dtype=int)
    film_capacity = np.array([row.amount_per_site_per_activity for row in film.values()])
    exchange_constant = np.array([row.exchange_s_inv for row in film.values()])
    film_initial = film_capacity * np.array([row.initial_activity for row in film.values()])
    film_bulk = film_capacity * np.array([external[name] for name in film])
    inventory = slice(len(stoich), len(stoich) + len(film))
    exchange = slice(inventory.stop, inventory.stop + len(film))
    activity_cols = np.concatenate((np.arange(size), film_cols))
    state_cols = np.r_[np.arange(size), np.arange(inventory.start, inventory.stop)]
    scales = np.r_[np.ones(size), 1 / film_capacity]
    if not all(np.isfinite(v).all() for v in (film_initial, film_bulk, scales)):
        raise ValueError("film_boundary_inventory_scale_out_of_range")
    # Sparse mass-action factors for derivatives at exactly zero coverage.
    # Evaluating powers with the differentiated exponent reduced by one
    # avoids the undefined rate/coverage expression at a vacant species.
    derivative_terms = []
    for powers in (left, right):
        rows, cols = powers[:, activity_cols].nonzero()
        coefficients = powers[rows, activity_cols[cols]]
        exponents = powers[rows].copy()
        exponents[np.arange(len(cols)), activity_cols[cols]] -= 1
        derivative_terms.append((rows, cols, coefficients, exponents))

    def barrier_shift(x):
        shift = barrier_slopes @ np.maximum(x, 0.0) - offsets
        if not np.isfinite(shift).all() or np.any(base_barriers + shift < 0):
            raise ValueError("coverage_dependent_barrier_out_of_range")
        return shift

    def rate_constants(x):
        if not dynamic_barriers:
            return kf, kr
        constants = np.exp(log_constants - barrier_shift(x) / thermal_ev)
        if np.any(constants <= 0) or not np.isfinite(constants).all():
            raise ValueError("coverage_dependent_rate_out_of_range")
        return constants

    def activities_at(state):
        values = np.concatenate((state[:size], fixed))
        if film:
            values[film_cols] = state[inventory] / film_capacity
        return values

    forward_product = _activity_product(left)
    reverse_product = _activity_product(right)

    def directional(state):
        activities = activities_at(state)
        forward, reverse = rate_constants(state[:size])
        return forward * forward_product(activities), reverse * reverse_product(activities)

    def flux_gradient(state):
        x = state[:size]
        activities = activities_at(state)
        directional_rates = rate_constants(x)
        gradient = np.zeros((len(rates), len(activity_cols)))
        for sign, terms, constants in zip(
            (1, -1), derivative_terms, directional_rates, strict=True
        ):
            rows, cols, coefficients, exponents = terms
            gradient[rows, cols] += (
                sign * constants[rows] * coefficients * np.prod(activities**exponents, axis=1)
            )
        if dynamic_barriers:
            forward = directional_rates[0] * forward_product(activities)
            reverse = directional_rates[1] * reverse_product(activities)
            gradient[:, :size] -= (
                (forward[:, None] * barrier_slopes[0] - reverse[:, None] * barrier_slopes[1])
                * (x >= 0)
                / thermal_ev
            )
        return gradient * scales if film else gradient

    def jacobian(_time, state):
        gradient = flux_gradient(state)
        out = np.zeros((len(state), len(state)))
        change = stoich @ gradient
        if not film:
            out[: len(stoich), :size] = change
            if integrate_flux:
                out[len(stoich) :, :size] = gradient
            return out
        out[: len(stoich), state_cols] = change
        out[inventory, state_cols] = change[film_cols]
        indices = state_cols[size:]
        out[indices, indices] -= exchange_constant
        out[np.arange(exchange.start, exchange.stop), indices] = -exchange_constant
        if integrate_flux:
            out[exchange.stop :, state_cols] = gradient
        return out

    surface_stoich_abs = np.abs(stoich[:size])

    def bulk_flux(state):
        return exchange_constant * (film_bulk - state[inventory])

    surface_scale = _surface_amount_scale(capacity, weights)
    film_scale = np.minimum(1.0, film_capacity)

    def residual_evidence(change, forward, reverse, supply):
        absolute = np.abs(change[:size])
        residual = float((absolute / surface_scale).max())
        gross = surface_stoich_abs @ (forward + reverse)
        resolution = float((np.spacing(gross) / surface_scale).max() * len(rates))
        result = {"surface_residual_per_site_s": float(absolute.max())}
        if film:
            film_change = np.abs(change[film_cols] + supply)
            film_gross = np.abs(stoich[film_cols]) @ (forward + reverse) + np.abs(supply)
            film_resolution = float((np.spacing(film_gross) / film_scale).max() * (len(rates) + 1))
            residual = max(residual, float((film_change / film_scale).max()))
            resolution = max(resolution, film_resolution)
            result["film_residual_per_site_s"] = float(film_change.max())
        return dict(
            residual_s_inv=residual,
            residual_resolution_s_inv=resolution,
            residual_within_tolerance=max(residual, resolution) <= net.residual_tolerance_s_inv,
            **result,
        )

    with np.errstate(over="raise", invalid="raise"):

        def rhs(_time, state):
            forward, reverse = directional(state)
            flux = forward - reverse
            change = stoich @ flux
            if not film:
                return np.concatenate((change, flux)) if integrate_flux else change
            supply = bulk_flux(state)
            return np.concatenate(
                (change, change[film_cols] + supply, supply, flux if integrate_flux else ())
            )

        initial_state = np.r_[
            x0, np.zeros_like(fixed), film_initial, np.zeros(len(film)),
            np.zeros(len(rates) if integrate_flux else 0),
        ]
        # Use the same physical scales for BDF absolute errors and residuals.
        atol = np.full(initial_state.shape, _TRANSIENT_ATOL)
        atol[:size] *= surface_scale
        atol[inventory] *= film_scale
        if np.any(atol <= 0):
            raise ValueError("kinetic_amount_below_integration_resolution")
        solution = solve_ivp(
            rhs,
            (0, net.time_s),
            initial_state,
            method="BDF",
            jac=jacobian,
            dense_output=bool(times),
            rtol=_TRANSIENT_RTOL,
            atol=atol,
        )
        if not solution.success:
            raise ValueError(f"integration_failed:{solution.message}")
        surface = solution.y[: len(x0)]
        if not np.isfinite(solution.y).all() or np.any(surface < -1e-11 * surface_scale[:, None]):
            raise ValueError("nonphysical_surface_amount")
        if not np.allclose(
            weights @ surface, capacity[:, None], atol=1e-11 * pool_scale[:, None], rtol=1e-8
        ):
            raise ValueError("integrated_site_balance_failure")
        if film and (
            solution.y[inventory].min() < -1e-11
            or (solution.y[inventory] / film_capacity[:, None]).min() < -1e-10
        ):
            raise ValueError("nonphysical_film_activity")
        endpoint = solution.y[:, -1].copy()
        endpoint[:size] = x = np.maximum(surface[:, -1], 0.0)
        endpoint[inventory] = np.maximum(endpoint[inventory], 0.0)
        forward, reverse = directional(endpoint)
        net_flux = forward - reverse
        change = stoich @ net_flux
    if not np.isfinite(change).all():
        raise ValueError("nonfinite_flux")
    residual_info = residual_evidence(change, forward, reverse, bulk_flux(endpoint))
    history = []
    for time in sorted(set([*times, net.time_s])) if times else []:
        sampled = solution.sol(time)
        amounts = sampled[: len(x0)]
        if np.any(amounts < -1e-10 * surface_scale) or not np.allclose(
            weights @ amounts, capacity, rtol=1e-8, atol=1e-11 * pool_scale
        ):
            raise ValueError("invalid_interpolated_coverage")
        amounts = np.maximum(amounts, 0.0)
        sampled[:size] = amounts
        if film and (
            np.any(sampled[inventory] < -1e-11)
            or np.any(sampled[inventory] / film_capacity < -1e-10)
        ):
            raise ValueError("nonphysical_interpolated_film_activity")
        sampled[inventory] = np.maximum(sampled[inventory], 0.0)
        sample_forward, sample_reverse = directional(sampled)
        derivative = stoich @ (sample_forward - sample_reverse)
        history.append(
            dict(
                time_s=time,
                coverage=dict(zip(net.initial, amounts.tolist(), strict=True)),
                **residual_evidence(derivative, sample_forward, sample_reverse, bulk_flux(sampled)),
                production_per_site_s=dict(
                    zip(external, derivative[len(x0) :].tolist(), strict=True)
                ),
                yield_per_site=dict(
                    zip(external, sampled[len(x0) : len(x0) + len(fixed)].tolist(), strict=True)
                ),
                **(
                    {
                        "film_activities": dict(
                            zip(film, (sampled[inventory] / film_capacity).tolist(), strict=True)
                        )
                    }
                    if film
                    else {}
                ),
            )
        )
    for rate, value, fwd, rev in zip(
        rates, net_flux.tolist(), forward.tolist(), reverse.tolist(), strict=True
    ):
        rate.update(
            net_flux_per_site_s=value, forward_flux_per_site_s=fwd, reverse_flux_per_site_s=rev
        )
    if dynamic_barriers:
        instantaneous = base_barriers + barrier_shift(x)
        for rate, (bf, br) in zip(rates, instantaneous.T.tolist(), strict=True):
            if net.lateral_interactions is None and rate["coverage_barrier"] is None:
                continue
            forward_rate, reverse_rate = eyring_pair(thermal_ev * elementary_charge, bf, br)
            rate.update(
                instantaneous_forward_barrier_ev=bf,
                instantaneous_reverse_barrier_ev=br,
                instantaneous_forward_s_inv=forward_rate,
                instantaneous_reverse_s_inv=reverse_rate,
                instantaneous_reaction_ev=bf - br,
            )
    # Count positive stoichiometric releases in *both* directions. A
    # spectator on both sides does not turn over. Do not derive a small
    # formation rate by subtracting nearly equal net and exchange fluxes.
    reservoir_stoich = stoich[len(x) :]
    formation = np.maximum(reservoir_stoich, 0) @ forward + np.maximum(-reservoir_stoich, 0) @ reverse
    gross = np.abs(reservoir_stoich) @ (forward + reverse)
    resolution = np.maximum(net.residual_tolerance_s_inv, np.spacing(gross) * len(rates))
    result = {
        "type": "open_mass_action",
        "kind": "prediction",
        "history": history,
        "steady_window": (
            "not_evaluated"
            if len(history) < 2
            else "within_tolerance"
            if all(row["residual_within_tolerance"] for row in history[-2:])
            else "unresolved"
        ),
        "yield_per_site": dict(
            zip(external, solution.y[len(x0) : len(x0) + len(fixed), -1].tolist(), strict=True)
        ),
        **({"extent": solution.y[-len(rates) :, -1].tolist()} if integrate_flux else {}),
        "normalization": "per_reference_site",
        "solver": "SciPy BDF",
        "solver_tolerances": {
            "policy": "site_capacity_v1",
            "rtol": _TRANSIENT_RTOL,
            "default_atol": _TRANSIENT_ATOL,
            "surface_atol": dict(zip(net.initial, atol[:size].tolist(), strict=True)),
            "film_inventory_atol": dict(zip(film, atol[inventory].tolist(), strict=True)),
        },
        "time_s": net.time_s,
        "initial": net.initial,
        "pools": net.pools,
        "coverage": dict(zip(net.initial, x.tolist(), strict=True)),
        "pool_totals": dict(zip(net.pools, (weights @ x).tolist(), strict=True)),
        "reservoir_activities": external,
        "flux_resolution_per_site_s": dict(zip(external, resolution.tolist(), strict=True)),
        "reservoir_formation_per_site_s": dict(zip(external, formation.tolist(), strict=True)),
        "reservoir_production_per_site_s": dict(
            zip(external, change[len(x) :].tolist(), strict=True)
        ),
        "rates": rates,
        "species": {
            n: s.model_dump(exclude={"ideal_solution"} if s.ideal_solution is None else None)
            for n, s in net.species.items()
        },
        "residual_tolerance_s_inv": net.residual_tolerance_s_inv,
        **residual_info,
    }
    if linearize:
        from scipy.linalg import orth

        surface_basis = orth(stoich[:size])
        basis = surface_basis
        if film:
            from scipy.linalg import block_diag

            basis = block_diag(basis, np.eye(len(film)))
        tangent = basis.T @ jacobian(0, endpoint)[np.ix_(state_cols, state_cols)] @ basis
        eigenvalues = np.linalg.eigvals(tangent)
        dominant = float(eigenvalues.real.max()) if tangent.size else None
        tolerance = (
            np.linalg.norm(tangent, ord=np.inf) * np.finfo(float).eps * size
            if tangent.size
            else 0.0
        )
        stable = "unresolved"
        active_coordinates = np.linalg.norm(basis, axis=1) > np.finfo(float).eps * size
        interior = bool(np.all(endpoint[state_cols][active_coordinates] > 1e-13))
        if residual_info["residual_within_tolerance"] and dominant is not None and interior:
            if dominant > tolerance:
                stable = "locally_unstable"
            elif dominant < -tolerance:
                stable = "locally_attracting"
        result["_steady_linearization"] = dict(
            status=stable,
            dominant_real_eigenvalue_s_inv=dominant,
            interior_of_reachable_subspace=interior,
            conservation_rank=size - surface_basis.shape[1],
            conservation_projection=dict(
                zip(
                    net.initial,
                    (x0 - surface_basis @ (surface_basis.T @ x0)).tolist(),
                    strict=True,
                )
            ),
            decay_rate_ratio=(
                float(-eigenvalues.real.min() / -dominant)
                if stable == "locally_attracting"
                else None
            ),
            integration=dict(
                function_evaluations=solution.nfev,
                jacobian_evaluations=solution.njev,
                lu_factorizations=solution.nlu,
                accepted_steps=len(solution.t) - 1,
                relative_tolerance=_TRANSIENT_RTOL,
                absolute_tolerance=_TRANSIENT_ATOL,
            ),
        )
    if net.lateral_interactions is not None:
        result["lateral_interactions"] = net.lateral_interactions.model_dump()
    result["integrated_balance_error"] = _integrated_balance(
        net,
        [*net.initial, *external],
        endpoint[: len(stoich)],
        np.concatenate((x0, np.zeros_like(fixed))),
    )
    if film:
        final_inventory = endpoint[inventory]
        incoming = endpoint[exchange]
        reaction = endpoint[film_cols]
        closure = final_inventory - film_initial - incoming - reaction
        scale = np.abs(final_inventory) + np.abs(film_initial) + np.abs(incoming) + np.abs(reaction)
        if np.any(np.abs(closure) > 1e-11 + 1e-8 * scale):
            raise ValueError("integrated_film_inventory_balance_failure")
        result["film_boundary"] = {
            name: {
                **row.model_dump(),
                "bulk_activity": external[name],
                "activity": float(final_inventory[i] / film_capacity[i]),
                "inventory_per_site": float(final_inventory[i]),
                "bulk_influx_per_site_s": float(supply),
                "integrated_bulk_influx_per_site": float(incoming[i]),
                "inventory_balance_error_per_site": float(closure[i]),
            }
            for i, (name, row, supply) in enumerate(
                zip(film, film.values(), bulk_flux(endpoint), strict=True)
            )
        }
    return result
