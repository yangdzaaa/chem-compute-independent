"""Serializable experimental design for fitting an open mean-field network."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from .kinetic_conditions import Conditions, PotentialResponse
from .kinetic_handoff import Input, Name
from .lattice_kmc_model import Model as LatticeModel
from .lattice_kmc_products import ProductSelectivity
from .open_kinetics import OpenNetwork

INPUT_VERSION = "chem.compute.kinetics-inference-input.v1"
Positive = Annotated[float, Field(gt=0)]
Time = Annotated[float, Field(ge=0)]


class DataSource(Input):
    kind: Literal["experimental", "synthetic", "replay", "native", "unknown"]
    ref: Name
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None


class Parameter(Input):
    id: Name
    kind: Literal["transition_state_shift", "species_energy_shift"]
    targets: list[Name] = Field(min_length=1, max_length=256)
    lower_ev: float
    upper_ev: float
    initial_ev: float
    entropy_reference_temperature_k: Positive | None = None

    @model_validator(mode="after")
    def validate_parameter(self):
        if (
            self.entropy_reference_temperature_k is not None
            and self.kind != "transition_state_shift"
        ):
            raise ValueError("entropy_term_requires_transition_state_shift")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("parameter_targets_must_be_distinct")
        if not self.lower_ev < self.upper_ev or not (
            self.lower_ev <= self.initial_ev <= self.upper_ev
        ):
            raise ValueError("parameter_initial_must_be_within_ordered_bounds")
        return self

    def temperature_factor(self, temperature_k):
        reference = self.entropy_reference_temperature_k
        return 1.0 if reference is None else temperature_k / reference


class ObservationTime(Input):
    mode: Literal["instantaneous", "window_mean", "steady"]
    end_s: Positive
    start_s: Time | None = None
    coverage_drift_tolerance_per_site: Positive | None = None
    flux_drift_tolerance_per_site_s: Positive | None = None
    film_activity_drift_tolerance: Positive | None = Field(
        default=None, description="Maximum dimensionless activity range in a steady film window."
    )

    @model_validator(mode="after")
    def validate_window(self):
        if self.mode == "instantaneous":
            if self.start_s is not None or self.coverage_drift_tolerance_per_site is not None:
                raise ValueError("instantaneous_observation_requires_only_end_time")
        elif self.start_s is None or self.start_s >= self.end_s:
            raise ValueError("observation_requires_positive_window_duration")
        if (self.mode == "steady") != (self.coverage_drift_tolerance_per_site is not None):
            raise ValueError("coverage_drift_tolerance_required_only_for_steady_observation")
        if self.flux_drift_tolerance_per_site_s is not None and self.mode != "steady":
            raise ValueError("flux_drift_tolerance_requires_steady_observation")
        if self.film_activity_drift_tolerance is not None and self.mode != "steady":
            raise ValueError("film_activity_drift_tolerance_requires_steady_observation")
        return self


class Noise(Input):
    model: Literal["gaussian", "log_gaussian"]
    sigma: Positive
    repeats: int = Field(
        default=1,
        ge=1,
        le=1_000_000,
        description="Number of independent repeats. Sigma is for one repeat; the reported value is an arithmetic or geometric mean for Gaussian or log-Gaussian errors.",
    )

    @property
    def mean_sigma(self):
        return self.sigma / self.repeats**0.5

    @model_validator(mode="after")
    def validate_mean_sigma(self):
        if self.mean_sigma == 0:
            raise ValueError("repeat_adjusted_sigma_below_float_resolution")
        return self


class Coverage(Input):
    kind: Literal["coverage"]
    species: Name
    unit: Literal["amount_per_reference_site", "fraction_of_pool_sites"]
    pool: Name | None = None

    @model_validator(mode="after")
    def validate_basis(self):
        if (self.unit == "fraction_of_pool_sites") != (self.pool is not None):
            raise ValueError("site_fraction_requires_one_pool")
        return self


class ProductFlux(Input):
    kind: Literal["flux"]
    product: Name
    unit: Literal["per_reference_site_s"]


class SiteCount(Input):
    kind: Literal["declared_site_count"]
    label: Name
    sites_per_reference_site: Positive


class Pool(Input):
    kind: Literal["pool_capacity"]
    pool: Name


class TOF(Input):
    kind: Literal["tof"]
    product: Name
    unit: Literal["s^-1"]
    denominator: Annotated[SiteCount | Pool, Field(discriminator="kind")]


class Selectivity(Input):
    kind: Literal["selectivity"]
    product: Name
    products: list[Name] = Field(min_length=2, max_length=128)
    unit: Literal["fraction"]

    @model_validator(mode="after")
    def validate_products(self):
        if len(set(self.products)) != len(self.products) or self.product not in self.products:
            raise ValueError("selectivity_requires_distinct_products_including_numerator")
        return self


Observable = Annotated[Coverage | ProductFlux | TOF | Selectivity, Field(discriminator="kind")]


class CSVRecord(Input):
    path: Name
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    record: int = Field(ge=1, description="Data-record ordinal, excluding header.")
    channel: Name
    columns: dict[str, str]


class Observation(Input):
    id: Name
    observable: Observable
    csv_record: CSVRecord | None = Field(default=None, exclude_if=lambda v: v is None)
    time: ObservationTime
    value: float
    noise: Noise
    source: DataSource | None = None
    conversion: "ObservationConversion | None" = None

    @model_validator(mode="after")
    def validate_observation(self):
        if self.noise.model == "log_gaussian" and self.value <= 0:
            raise ValueError("log_gaussian_observation_requires_positive_value")
        if isinstance(self.observable, Coverage) and self.time.mode == "window_mean":
            raise ValueError("window_mean_available_for_flux_tof_and_selectivity")
        if (
            isinstance(self.observable, Coverage)
            and self.time.flux_drift_tolerance_per_site_s is not None
        ):
            raise ValueError("flux_drift_tolerance_requires_a_product_observable")
        return self


class ObservationConversion(Input):
    unit: Name
    units_per_model_unit: Positive
    source: Name


class FitCondition(Input):
    id: Name
    group: Name
    partition: Literal["training", "holdout"]
    source: DataSource
    network: OpenNetwork
    che: Conditions | None = None
    potential_response: PotentialResponse | None = None
    observations: list[Observation] = Field(min_length=1, max_length=256)
    observation_correlation: list[list[float]] | None = Field(
        default=None,
        min_length=2,
        max_length=256,
        description=(
            "Correlation matrix in observation order for the standardized mean errors. "
            "Errors use the declared observable or natural-log space and are independent across conditions."
        ),
    )

    @model_validator(mode="after")
    def validate_condition_model(self):
        if self.che is not None and self.potential_response is not None:
            raise ValueError("potential_energy_grid_cannot_reapply_CHE")
        return self


class Profile(Input):
    parameter: Name
    values_ev: list[float] = Field(min_length=2, max_length=41)
    level: float = Field(default=0.95, gt=0, lt=1)
    refinement_steps: int = Field(default=0, ge=0, le=12)


class JointProfile(Input):
    parameters: list[Name] = Field(min_length=2, max_length=4)
    points_ev: list[list[float]] = Field(min_length=2, max_length=64)
    level: float = Field(default=0.95, gt=0, lt=1)


class ReplayLattice(Input):
    condition_id: Name
    document: LatticeModel
    site_type_pools: dict[Name, Name] = Field(min_length=1)
    event_budget: int = Field(ge=1, le=20_000)
    selectivity: ProductSelectivity
    independent_sample_streams: bool = False

    @model_validator(mode="after")
    def validate_mapping(self):
        if self.document.network is not None or any(
            rule.rate.mode != "open_network" for rule in self.document.rules
        ):
            raise ValueError("sample_lattice_requires_unbound_open_network_rules")
        if len(self.document.seeds) > 8:
            raise ValueError("sample_lattice_allows_up_to_eight_seeds")
        if self.selectivity.basis != "net_production":
            raise ValueError("sample_lattice_requires_net_product_selectivity")
        return self


class SampleReplay(Input):
    condition_ids: list[Name] = Field(min_length=1, max_length=8)
    max_samples: int = Field(default=8, ge=2, le=32)
    max_holdout_weighted_rmse: Positive
    require_training_marginal_support: bool = False
    lattice: (
        ReplayLattice | Annotated[list[ReplayLattice], Field(min_length=1, max_length=8)] | None
    ) = None

    @property
    def lattice_mappings(self):
        if self.lattice is None:
            return []
        return self.lattice if isinstance(self.lattice, list) else [self.lattice]


class DesignRange(Input):
    lower: float
    upper: float

    @model_validator(mode="after")
    def validate_range(self):
        if self.lower > self.upper:
            raise ValueError("design_range_requires_ordered_limits")
        return self


class DesignCandidate(Input):
    id: Name
    training_template: Name
    temperature_k: Positive | None = None
    potential_v: float | None = None
    ph: float | None = None
    observation_times_s: dict[Name, Positive] = Field(default_factory=dict)
    measurement_sigmas: dict[Name, Positive] = Field(default_factory=dict)
    correlation: list[list[float]] | None = None
    cost: Positive = 1.0


class DesignPortfolio(Input):
    cost_budget: Positive
    max_conditions: int = Field(ge=1, le=16)
    max_combinations: int = Field(default=1000, ge=1, le=20000)
    cross_candidate_correlation: list[list[float]] | None = Field(
        default=None, min_length=2, max_length=256
    )


class ExperimentDesign(Input):
    candidates: list[DesignCandidate] = Field(min_length=1, max_length=64)
    temperature_k: DesignRange | None = None
    potential_v: DesignRange | None = None
    ph: DesignRange | None = None
    observation_time_s: DesignRange | None = None
    max_forward_solves_per_candidate: int = Field(default=100, ge=1, le=4000)
    portfolio: DesignPortfolio | None = None


class Settings(Input):
    starts: int = Field(default=4, ge=1, le=64)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    max_nfev_per_start: int = Field(default=80, ge=1, le=2000)
    difference_step_ev: Positive = 1e-5
    rank_rtol: float = Field(default=1e-6, gt=0, lt=1)
    cross_validate: bool = False
    bootstrap_replicates: int = Field(default=0, ge=0, le=2000)
    bootstrap_method: Literal["parametric", "condition_groups"] = "parametric"
    bootstrap_starts: int = Field(default=1, ge=1, le=8)
    interval_level: float = Field(default=0.95, gt=0, lt=1)
    profiles: list[Profile] = Field(default_factory=list, max_length=32)
    joint_profiles: list[JointProfile] = Field(default_factory=list, max_length=8)
    holdout_intervals: bool = Field(
        default=False,
        description="Estimate pointwise parameter and future observation intervals from the training Jacobian.",
    )
    sample_replay: SampleReplay | None = None
    experiment_design: ExperimentDesign | None = None
    compare_constant_barrier: bool = False


class Output(Input):
    detail: Literal["full", "summary"] = "full"
    include_checkpoint: bool = False
    forward_cache_entries: int = Field(default=0, ge=0, le=64)
    reuse_forward_cache_only: bool = False
    reuse_unchanged_fit_units: bool = False

    @model_validator(mode="after")
    def validate_cache_request(self):
        if self.reuse_forward_cache_only and self.reuse_unchanged_fit_units:
            raise ValueError("choose_one_checkpoint_update_mode")
        if self.reuse_forward_cache_only and not self.forward_cache_entries:
            raise ValueError("forward_cache_entries_required_for_cache_only_refit")
        return self


class InferenceInput(Input):
    version: Literal[INPUT_VERSION] = INPUT_VERSION
    parameters: list[Parameter] = Field(min_length=1, max_length=32)
    conditions: list[FitCondition] = Field(min_length=1, max_length=256)
    settings: Settings = Field(default_factory=Settings)
    output: Output = Field(default_factory=Output)
