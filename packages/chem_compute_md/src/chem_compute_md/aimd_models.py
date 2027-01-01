"""Input models shared by the AIMD domain and its MCP schema discovery."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EXPORT_SCHEMA = "chem.compute.md.aimd-relabel.v1"


def _check_lag_edges(edges):
    if edges and (len(edges) < 2 or edges[0] < 0 or any(a >= b for a, b in pairwise(edges))):
        raise ValueError("lag edges require at least two increasing nonnegative times")


class Segment(BaseModel):
    """One file set from a single run or restart, in saved-frame order."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    format: Literal["vasprun_xml", "vasp_xdatcar", "cp2k_xyz", "qe_pw_output", "mlmd_extxyz"]
    path: Path
    input_path: Path | None = Field(
        default=None,
        description="Optional original CP2K input or explicit-cell PWscf input.",
    )
    qe_upf_paths: dict[str, Path] = Field(
        default_factory=dict,
        max_length=32,
        exclude_if=lambda value: not value,
        description=(
            "Optional PWscf literal UPF references to project-local copies, as in "
            "inspect_engine_run.artifacts. Bind SHA-256 receipts and recheck native SCF "
            "checksums when printed. No automatic search."
        ),
    )
    qe_expected_sha256: dict[str, Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Sealed QE handoff: SHA-256 by segment role, including qe_upf:<literal reference>.",
    )
    qe_xml_path: Path | None = Field(
        default=None,
        description="Closed PWscf fixed-cell MD data-file-schema.xml with evaluated ionic steps.",
    )
    source_kind: Literal["native_output", "replay", "synthetic", "unknown"] = "unknown"
    task_ref: str | None = Field(default=None, min_length=1, max_length=256)
    method_ref: str | None = Field(default=None, min_length=1, max_length=256)
    first_native_step: int | None = Field(
        default=None,
        ge=0,
        description="First native step. VASP XML defaults to 1; PWscf ordinal defaults to 0.",
    )
    step_offset: int = Field(
        default=0, description="Add to native step to recover the global step."
    )
    time_offset_fs: float = Field(default=0, description="Add to native time after restart.")
    step_interval: int = Field(default=1, ge=1, description="Expected stride in integrator steps.")
    timestep_fs: float | None = Field(default=None, gt=0, description="Integrator timestep in fs.")
    expected_last_step: int | None = Field(
        default=None,
        ge=0,
        description="Require this native final step before committing the segment.",
    )
    thermo_path: Path | None = None
    log_path: Path | None = None
    time_path: Path | None = Field(
        default=None,
        description="Step-indexed CSV with header step,time_fs; times are segment-local.",
    )
    stress_path: Path | None = Field(
        default=None, description="Step-indexed CSV with header step,time_fs,xx,yy,zz,yz,xz,xy."
    )
    stress_unit: Literal["GPa", "kbar", "eV/angstrom^3", "Ha/bohr^3"] | None = None
    stress_sign: Literal["pressure_positive", "tensile_positive"] | None = None
    pressure_path: Path | None = Field(
        default=None, description="Step-indexed scalar CSV with header step,time_fs,pressure."
    )
    pressure_unit: (
        Literal["Pa", "bar", "kbar", "GPa", "atm", "eV/angstrom^3", "Ha/bohr^3"] | None
    ) = None
    pressure_kind: Literal["hydrostatic_stress", "thermodynamic"] | None = None
    trajectory_id: str | None = Field(default=None, min_length=1, max_length=256)
    force_path: Path | None = None
    vasp_force_unit: Literal["eV/angstrom", "hartree/bohr"] | None = Field(
        default=None, description="Units of a VASP step- and time-indexed Cartesian force XYZ."
    )
    velocity_path: Path | None = Field(
        default=None,
        description="Step-indexed XYZ with i=, time= and ordered species. Valid for either engine.",
    )
    velocity_unit: Literal["angstrom/fs", "angstrom/ps", "bohr/atomic_time", "m/s"] | None = None
    velocity_contcar_path: Path | None = Field(
        default=None, description="VASP CONTCAR velocity snapshot with explicit species."
    )
    velocity_contcar_native_step: int | None = Field(default=None, ge=0)
    velocity_contcar_time_fs: float | None = Field(
        default=None, description="Segment-local time of the VASP CONTCAR snapshot."
    )
    cell_path: Path | None = None
    fixed_cell_angstrom: list[tuple[float, float, float]] | None = Field(
        default=None, min_length=3, max_length=3, description="Three Cartesian row vectors in Å."
    )
    pbc: tuple[bool, bool, bool] = (True, True, True)
    cp2k_force_unit: Literal["hartree/bohr", "eV/angstrom"] = "hartree/bohr"
    cp2k_position_unit: Literal["angstrom", "bohr"] = "angstrom"
    xdatcar_step_scale: int = Field(default=1, ge=1)
    xdatcar_step_offset: int = 0
    allow_partial_tail: bool = Field(
        default=False, description="Accept the complete prefix of the final, still-open segment."
    )
    pause_on_companion_conflict: bool = Field(
        default=False,
        description="Pause an open segment at a missing, nonmonotone or conflicting companion record.",
    )
    sparse_companions: list[Literal["velocity", "pressure", "stress", "force", "thermo", "log"]] = (
        Field(
            default_factory=list,
            max_length=6,
            description="Declared slower streams. A missing row contributes unknown evidence.",
        )
    )
    fill_missing_steps: bool = Field(
        default=False,
        description="Fill previously missing steps bracketed by verified observations.",
    )

    @model_validator(mode="after")
    def check_format(self) -> Segment:
        if self.format == "mlmd_extxyz":
            if self.timestep_fs is None or not self.trajectory_id:
                raise ValueError("mlmd_extxyz requires timestep_fs and the embedded trajectory_id")
            if (
                self.paths().keys() != {"path"}
                or self.allow_partial_tail
                or self.step_offset
                or self.time_offset_fs
                or self.fixed_cell_angstrom is not None
            ):
                raise ValueError("MLMD requires closed, self-contained extxyz with global clocks")
        if self.input_path is not None and self.format not in {"cp2k_xyz", "qe_pw_output"}:
            raise ValueError("input_path is supported for CP2K and PWscf sources")
        if self.qe_upf_paths and (self.format != "qe_pw_output" or self.input_path is None):
            raise ValueError("PWscf UPF copies require a paired QE input and output")
        if self.qe_expected_sha256 is not None and (
            not self.qe_upf_paths or self.qe_expected_sha256.keys() != self.paths().keys()
        ):
            raise ValueError("sealed PWscf handoff requires hashes for all files including UPF copies")
        if self.qe_xml_path is not None and (
            self.format != "qe_pw_output"
            or self.input_path is None
            or self.timestep_fs is None
            or self.step_interval != 1
        ):
            raise ValueError("PWscf MD XML requires its input, timestep and unit step stride")
        if self.format == "qe_pw_output" and (
            self.allow_partial_tail
            or self.log_path
            or self.force_path
            or self.thermo_path
            or self.velocity_contcar_path
            or self.fill_missing_steps
        ):
            raise ValueError(
                "PWscf requires a closed stdout segment with embedded force, energy and SCF evidence"
            )
        if (self.velocity_path is None) != (self.velocity_unit is None):
            raise ValueError("velocity_path and velocity_unit must be declared together")
        snapshot_fields = (
            self.velocity_contcar_path,
            self.velocity_contcar_native_step,
            self.velocity_contcar_time_fs,
        )
        if any(value is not None for value in snapshot_fields) and (
            self.format == "cp2k_xyz"
            or self.velocity_path is not None
            or any(value is None for value in snapshot_fields)
        ):
            raise ValueError(
                "VASP CONTCAR velocity requires its own path, native step and local time"
            )
        if self.stress_path is not None and (self.stress_unit is None or self.stress_sign is None):
            raise ValueError("stress CSV requires explicit stress_unit and stress_sign")
        if self.stress_path is None and (
            self.stress_unit is not None or self.stress_sign is not None
        ):
            raise ValueError("stress unit and sign apply to stress_path")
        pressure_fields = (self.pressure_path, self.pressure_unit, self.pressure_kind)
        if any(pressure_fields) and not all(pressure_fields):
            raise ValueError(
                "pressure_path, pressure_unit and pressure_kind must be declared together"
            )
        if self.time_path is not None and self.timestep_fs is not None:
            raise ValueError("declare either explicit time_path or fixed timestep_fs")
        if self.format == "cp2k_xyz":
            if self.vasp_force_unit is not None:
                raise ValueError("vasp_force_unit applies only to VASP force companions")
            if (self.cell_path is None) == (self.fixed_cell_angstrom is None):
                raise ValueError("CP2K requires exactly one .cell file or declared fixed cell")
        elif self.cell_path is not None or self.fixed_cell_angstrom is not None:
            raise ValueError("VASP and PWscf geometry and cell must come from their native output")
        if self.format != "cp2k_xyz" and (self.force_path is None) != (
            self.vasp_force_unit is None
        ):
            raise ValueError("VASP force_path and vasp_force_unit must be declared together")
        if self.format != "vasp_xdatcar" and (
            self.xdatcar_step_scale != 1 or self.xdatcar_step_offset
        ):
            raise ValueError("configuration-marker mapping is only for XDATCAR")
        if self.fill_missing_steps and self.allow_partial_tail:
            raise ValueError("historical gap repair requires a closed segment")
        if len(set(self.sparse_companions)) != len(self.sparse_companions) or any(
            getattr(self, f"{role}_path") is None for role in self.sparse_companions
        ):
            raise ValueError("sparse companions must name unique supplied streams")
        return self

    @property
    def engine(self) -> str:
        if self.format == "mlmd_extxyz":
            return "mlmd"
        return (
            "cp2k"
            if self.format == "cp2k_xyz"
            else "qe"
            if self.format == "qe_pw_output"
            else "vasp"
        )

    def resolved(self, resolve) -> Segment:
        updates = {key: resolve(path) for key, path in self._file_fields().items()}
        if self.qe_upf_paths:
            updates["qe_upf_paths"] = {name: resolve(path) for name, path in self.qe_upf_paths.items()}
        return self.model_copy(update=updates)

    def paths(self) -> dict[str, Path]:
        # Names from the QE deck are identifiers only, never paths to open.
        return self._file_fields() | {f"qe_upf:{name}": path for name, path in self.qe_upf_paths.items()}

    def _file_fields(self) -> dict[str, Path]:
        return {
            name: path
            for name in (
                "path",
                "input_path",
                "qe_xml_path",
                "thermo_path",
                "force_path",
                "velocity_path",
                "velocity_contcar_path",
                "cell_path",
                "log_path",
                "time_path",
                "stress_path",
                "pressure_path",
            )
            if (path := getattr(self, name)) is not None
        }


class TrajectorySourceError(ValueError):
    """Structured input diagnostic with a source location."""

    def __init__(self, code: str, message: str, *, path: Path | None = None, step=None):
        self.code = code
        self.path = path
        self.step = step
        self.ingest_attempt: dict | None = None
        super().__init__(message)

    def as_dict(self) -> dict:
        return dict(
            code=self.code,
            message=str(self),
            path=str(self.path) if self.path else None,
            native_step=self.step,
        )


class InterfaceOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    surface_atoms: list[int] = Field(min_length=1)
    oxygen_atoms: list[int] = Field(min_length=1)
    hydrogen_atoms: list[int] = Field(default_factory=list)
    coordination_cutoff_angstrom: float = Field(gt=0)
    oh_cutoff_angstrom: float = Field(default=1.25, gt=0)
    oh_assignment_margin_angstrom: float = Field(default=0.1, ge=0)
    transfer_confirmation_frames: int = Field(default=2, ge=1)
    transfer_max_unknown_frames: int = Field(default=2, ge=0)
    event_limit: int = Field(default=1000, ge=0, le=10000)
    surface_cell_axes: tuple[Literal[0, 1, 2], Literal[0, 1, 2]] | None = Field(
        default=None,
        description="Two periodic cell axes defining the interfacial area.",
    )


class SamplingWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    first_step: int | None = None
    last_step: int | None = None

    def sql_args(self) -> tuple:
        first = self.first_step if self.first_step is not None else -(2**63)
        last = self.last_step if self.last_step is not None else 2**63 - 1
        if first > last:
            raise ValueError("analysis window first_step exceeds last_step")
        return first, last


class BiasMethod(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class BlueMoon(BiasMethod):
    kind: Literal["blue_moon"]
    target: float
    target_tolerance: float = Field(gt=0)
    multiplier_to_gradient_sign: Literal[1, -1]


class Umbrella(BiasMethod):
    kind: Literal["umbrella"]
    center: float
    k_kj_mol_per_cv2: float = Field(gt=0)
    bias_tolerance_kj_mol: float = Field(gt=0)
    period: float | None = Field(default=None, gt=0)


class Metadynamics(BiasMethod):
    kind: Literal["well_tempered_metadynamics"]
    bias_factor: float = Field(gt=1)


class BiasOptions(SamplingWindow):
    cv_unit: Literal["angstrom", "nm", "rad", "deg", "dimensionless"]
    temperature_k: float = Field(gt=0)
    energy_unit: Literal["kJ/mol", "eV", "hartree"]
    method_ref: str = Field(min_length=1, max_length=256)
    converged_only: bool = True
    distance_atoms: tuple[int, int] | None = None
    distance_tolerance: float = Field(default=1e-4, gt=0)
    method: Annotated[BlueMoon | Umbrella | Metadynamics, Field(discriminator="kind")]


class DynamicsContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_ref: str = Field(min_length=1, max_length=256)
    integrator: str = Field(min_length=1, max_length=128)
    thermostat: str | None = Field(default=None, min_length=1, max_length=128)
    barostat: str | None = Field(default=None, min_length=1, max_length=128)
    constraint_dof_beyond_frozen: int | None = Field(default=None, ge=0)
    removed_com_dof: int | None = Field(default=None, ge=0, le=3)


class SamplingOptions(SamplingWindow):
    ensemble: Literal["NVE", "NVT", "NPT", "unknown"] = "unknown"
    target_temperature_k: float | None = Field(default=None, gt=0)
    temperature_tolerance_k: float | None = Field(default=None, ge=0)
    max_abs_drift_ev_per_atom_ps: float | None = Field(default=None, ge=0)
    extended_energy_applicable: bool = False
    scf_policy: Literal["exclude_failed", "converged_only"] = "exclude_failed"
    kinetic_degrees_of_freedom: int | None = Field(default=None, ge=1)
    dynamics_context: DynamicsContext | None = Field(
        default=None,
        description="Caller-verified ensemble method and degrees-of-freedom evidence.",
    )
    nve_kinetic_source: Literal["reported", "velocities"] = "reported"
    mass_overrides_amu: dict[int, float] = Field(default_factory=dict)
    frozen_atoms: list[int] = Field(default_factory=list, max_length=2048)
    pressure_tensor_statistics: bool = False
    uncertainty_block_frames: int | None = Field(
        default=None,
        ge=2,
        le=100000,
        description="Nonoverlapping block length for the selected observable on a uniform time grid.",
    )
    target_pressure_gpa: float | None = None
    pressure_tolerance_gpa: float | None = Field(default=None, ge=0)
    target_density_g_cm3: float | None = Field(default=None, gt=0)
    density_tolerance_g_cm3: float | None = Field(default=None, ge=0)
    observable: Literal[
        "temperature_k",
        "potential_ev",
        "nve_total_ev",
        "extended_conserved_ev",
        "interface_oxygen_count",
        "surface_coordination_sum",
        "interfacial_water_count",
        "interface_oxygen_per_angstrom2",
        "interfacial_water_per_angstrom2",
        "volume_angstrom3",
        "mass_density_g_cm3",
        "velocity_temperature_k",
        "velocity_total_ev",
        "reported_thermodynamic_pressure_gpa",
    ] = "potential_ev"
    maximum_lag_frames: int = Field(default=128, ge=4, le=4096)
    correlation_lag_edges_fs: list[float] = Field(
        default_factory=list,
        max_length=33,
        description="Physical lag bin edges for the selected observable at irregular save times.",
    )
    max_correlation_interval_fs: float | None = Field(
        default=None,
        gt=0,
        description="Split physical lag pairing above this save interval.",
    )
    interface: InterfaceOptions | None = None

    @model_validator(mode="after")
    def check_ensemble_targets(self) -> SamplingOptions:
        _check_lag_edges(self.correlation_lag_edges_fs)
        if self.max_correlation_interval_fs is not None and not self.correlation_lag_edges_fs:
            raise ValueError("a maximum correlation interval requires physical lag edges")
        if self.dynamics_context is not None:
            thermostat = (self.dynamics_context.thermostat or "").strip().casefold()
            barostat = (self.dynamics_context.barostat or "").strip().casefold()
            if (
                (self.ensemble == "NVE" and thermostat not in {"", "none"})
                or (self.ensemble in {"NVE", "NVT"} and barostat not in {"", "none"})
                or (self.ensemble in {"NVT", "NPT"} and thermostat == "none")
                or (self.ensemble == "NPT" and barostat == "none")
            ):
                raise ValueError("declared thermostat or barostat conflicts with the ensemble")
        if self.observable in {
            "interface_oxygen_per_angstrom2",
            "interfacial_water_per_angstrom2",
        } and (self.interface is None or self.interface.surface_cell_axes is None):
            raise ValueError("interfacial areal observables require surface_cell_axes")
        for target, tolerance in (
            (self.target_pressure_gpa, self.pressure_tolerance_gpa),
            (self.target_density_g_cm3, self.density_tolerance_g_cm3),
        ):
            if target is None and tolerance is not None:
                raise ValueError("pressure and density tolerances require a corresponding target")
            if target is not None and self.ensemble != "NPT":
                raise ValueError("pressure and density target checks require NPT")
        if any(index < 0 or mass <= 0 for index, mass in self.mass_overrides_amu.items()):
            raise ValueError("mass overrides require zero-based indices and positive masses")
        return self


class VibrationOptions(SamplingWindow):
    velocity_source: Literal["reported", "coordinate_difference"]
    coordinate_frame: Literal["cartesian", "remove_cell_affine"] = "cartesian"
    displacement_bound_angstrom: float | None = Field(
        default=None, gt=0, description="Physical upper bound on motion between saved coordinates."
    )
    sampling_interval_fs: float | None = Field(default=None, gt=0)
    block_frames: int = Field(default=256, ge=8, le=8192)
    window: Literal["hann", "boxcar", "blackman"] = "hann"
    remove_mean: bool = True
    mass_weighted: bool = True
    atoms: list[int] | None = Field(default=None, min_length=1, max_length=2048)
    frozen_atoms: list[int] = Field(default_factory=list, max_length=2048)
    mass_overrides_amu: dict[int, float] = Field(default_factory=dict)
    kinetic_degrees_of_freedom: int | None = Field(default=None, ge=1)
    converged_only: bool = False
    sample_limit: int = Field(default=0, ge=0, le=32)
    sample_offset: int = Field(default=0, ge=0)
    spectral_block_offset: int = Field(default=0, ge=0)
    spectral_block_limit: int = Field(default=0, ge=0, le=32)
    analysis_max_frequency_thz: float | None = Field(default=None, gt=0)
    spectral_uncertainty: bool = Field(
        default=False, description="Estimate per-bin standard errors across complete blocks."
    )
    grouping: Literal["all", "element", "molecule", "interface_layer"] = "all"
    molecule_groups: dict[str, list[int]] = Field(default_factory=dict, max_length=128)
    interface_surface_atoms: list[int] = Field(default_factory=list, max_length=2048)
    interface_layer_cutoff_angstrom: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_velocity_source(self) -> VibrationOptions:
        if self.spectral_uncertainty and self.sampling_interval_fs is None:
            raise ValueError("spectral_uncertainty requires a sampling interval")
        if self.velocity_source == "coordinate_difference":
            if self.displacement_bound_angstrom is None:
                raise ValueError("coordinate differentiation requires a displacement bound")
        elif self.coordinate_frame != "cartesian" or self.displacement_bound_angstrom is not None:
            raise ValueError(
                "coordinate frame and displacement bound apply to coordinate differences"
            )
        if bool(self.molecule_groups) != (self.grouping == "molecule"):
            raise ValueError("molecule grouping requires explicit molecule_groups")
        layer_settings = (
            bool(self.interface_surface_atoms),
            self.interface_layer_cutoff_angstrom is not None,
        )
        if layer_settings != (self.grouping == "interface_layer",) * 2:
            raise ValueError("interface layer grouping requires both surface atoms and a cutoff")
        if self.analysis_max_frequency_thz is not None and (
            self.sampling_interval_fs is None
            or self.analysis_max_frequency_thz >= 500 / self.sampling_interval_fs
        ):
            raise ValueError(
                "analysis_max_frequency_thz requires a declared interval and a frequency below Nyquist"
            )
        return self


class MsdFitHandoff(BaseModel):
    """Explicit inclusive bin range for an elemental, three-coordinate MSD."""

    model_config = ConfigDict(extra="forbid", strict=True)
    element: str = Field(min_length=1, max_length=3)
    first_bin: int = Field(ge=0, description="First selected MSD bin, zero based.")
    last_bin: int = Field(ge=2, description="Last selected MSD bin, inclusive.")


class DisplacementOptions(SamplingWindow):
    max_displacement_angstrom: float = Field(
        gt=0, description="Physical upper bound per saved interval."
    )
    max_interval_fs: float = Field(
        gt=0, description="Break a displacement block above this physical time interval."
    )
    coordinate_frame: Literal["cartesian", "remove_cell_affine"] = "cartesian"
    atoms: list[int] | None = Field(default=None, min_length=1, max_length=2048)
    molecules: dict[str, list[int]] = Field(default_factory=dict, max_length=32)
    mass_overrides_amu: dict[int, float] = Field(default_factory=dict)
    drift_reference_atoms: list[int] = Field(
        default_factory=list,
        max_length=2048,
        description="Disjoint atoms whose mass-weighted displacement defines the moving reference.",
    )
    msd_lag_edges_fs: list[float] = Field(
        default_factory=list,
        max_length=33,
        description="Physical lag bin edges in fs for in-block elemental MSD from stored frame pairs.",
    )
    msd_fit_handoff: MsdFitHandoff | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Prepare md_analysis_diffusion_from_msd inputs from at least three occupied "
        "lag bins for one active element. No automatic fit or qualification.",
    )
    surface_atoms: list[int] = Field(default_factory=list, max_length=2048)
    surface_cutoff_angstrom: float | None = Field(default=None, gt=0)
    converged_only: bool = False
    block_limit: int = Field(default=8, ge=0, le=32)
    block_offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_surface(self) -> DisplacementOptions:
        if bool(self.surface_atoms) != (self.surface_cutoff_angstrom is not None):
            raise ValueError("surface_atoms and surface_cutoff_angstrom must be declared together")
        if self.surface_atoms and not self.molecules:
            raise ValueError("surface identity requires explicit molecules and anchor atoms")
        _check_lag_edges(self.msd_lag_edges_fs)
        fit = self.msd_fit_handoff
        if fit and (fit.last_bin < fit.first_bin + 2 or fit.last_bin >= len(self.msd_lag_edges_fs) - 1):
            raise ValueError("msd_fit_handoff requires at least three consecutive declared bins")
        return self


class LocalEnvironment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    centers: list[int] = Field(min_length=1, max_length=1024)
    neighbors: list[int] = Field(min_length=1, max_length=10000)
    cutoff_angstrom: float = Field(gt=0)


class PairEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    atoms: tuple[int, int] = Field(description="Two distinct zero-based atom indices.")
    enter_angstrom: float = Field(gt=0)
    leave_angstrom: float = Field(gt=0)
    before_fs: float = Field(ge=0)
    after_fs: float = Field(ge=0)
    direction: Literal["enter", "leave", "both"] = "both"
    persistence_frames: int = Field(default=1, ge=1, le=128)
    persistence_fs: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_pair(self) -> PairEvent:
        if min(self.atoms) < 0 or self.atoms[0] == self.atoms[1]:
            raise ValueError("pair event requires distinct zero-based atom indices")
        if self.enter_angstrom >= self.leave_angstrom:
            raise ValueError("pair event exit threshold must exceed entry threshold")
        return self


class InterfaceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal[
        "coadsorption", "hydrogen_bond", "proton_transfer", "dissociation", "multicenter_binding"
    ]
    atoms: tuple[int, ...] | None = Field(
        default=None,
        min_length=2,
        max_length=32,
        description="Surface/adsorbate/adsorbate, donor/hydrogen/acceptor, or mobile atom followed by its coordination centers.",
    )
    coordination_pairs: list[tuple[int, int]] | None = Field(
        default=None,
        min_length=2,
        max_length=16,
        description="Explicit donor-site contacts for multicenter binding, in place of atoms.",
    )
    enter_angstrom: float = Field(default=3.0, gt=0)
    leave_angstrom: float = Field(default=3.5, gt=0)
    minimum_dha_angle_deg: float = Field(default=150, gt=0, le=180)
    persistence_frames: int = Field(default=2, ge=2, le=100)
    minimum_event_separation_fs: float = Field(gt=0)
    before_fs: float = Field(ge=0)
    after_fs: float = Field(ge=0)

    @model_validator(mode="after")
    def check_event(self) -> InterfaceEvent:
        pairs = self.coordination_pairs
        if pairs is not None and (
            self.kind != "multicenter_binding"
            or self.atoms is not None
            or any(min(pair) < 0 or pair[0] == pair[1] for pair in pairs)
            or len({tuple(sorted(pair)) for pair in pairs}) != len(pairs)
        ):
            raise ValueError(
                "coordination_pairs requires multicenter_binding and unique atom pairs"
            )
        if self.kind == "proton_transfer" and self.atoms is not None:
            raise ValueError(
                "proton transfer uses interface.oxygen_atoms and interface.hydrogen_atoms"
            )
        if (
            pairs is None
            and self.kind != "proton_transfer"
            and (
                self.atoms is None
                or min(self.atoms) < 0
                or len(set(self.atoms)) != len(self.atoms)
                or (self.kind in {"coadsorption", "hydrogen_bond"} and len(self.atoms) != 3)
                or (self.kind == "multicenter_binding" and len(self.atoms) < 3)
            )
        ):
            raise ValueError(
                "contact event requires distinct zero-based atom indices with matching arity"
            )
        if self.enter_angstrom >= self.leave_angstrom:
            raise ValueError("contact exit distance must exceed entry distance")
        return self


class InterfaceEventWitnesses(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    conditions: list[InterfaceEvent] = Field(min_length=1, max_length=2)
    lookback_fs: float = Field(gt=0)
    minimum_shared_atoms: int = Field(default=2, ge=1, le=3)


class SelectionOptions(SamplingWindow):
    observable: Literal[
        "temperature_k",
        "potential_ev",
        "volume_angstrom3",
        "interface_oxygen_count",
        "interfacial_water_count",
        "surface_coordination_sum",
    ] = "potential_ev"
    edges: list[float] = Field(default_factory=list, max_length=100)
    per_stratum: int = Field(default=1, ge=1, le=20)
    minimum_spacing_fs: float | None = Field(default=None, gt=0)
    seed: int = 0
    maximum_lag_frames: int = Field(default=128, ge=4, le=4096)
    interface: InterfaceOptions | None = None
    local_environment: LocalEnvironment | None = None
    max_frames: int | None = Field(default=None, ge=1, le=1980)
    max_export_bytes: int | None = Field(default=None, ge=1)
    minimum_environment_distance_angstrom: float | None = Field(
        default=None,
        gt=0,
        description="Minimum RMS distance between selected per-species mean nearest-neighbor descriptors.",
    )
    converged_only: bool = False
    retry_only: bool = Field(
        default=False,
        description="Select only explicit rejected or withdrawn feedback steps.",
    )
    pair_event: PairEvent | None = None
    interface_event: InterfaceEvent | None = None
    interface_event_witnesses: InterfaceEventWitnesses | None = None
    include_event_background: bool = False
    stratify_event_phase: bool = Field(
        default=False,
        description="Give before, observation and after their own sampling strata.",
    )
    static_geometry_format: Literal["vasp", "cp2k", "qe"] | None = Field(
        default=None,
        description="Also publish VASP POSCAR, CP2K Cartesian XYZ, or QE explicit-cell geometry cards.",
    )
    vasp_species_order: list[str] | None = Field(
        default=None, min_length=1, max_length=118, exclude_if=lambda value: value is None,
        description="For VASP only, group POSCAR sites in the explicit species order. "
        "Return zero-based permutations in both directions. No pseudopotentials generated.",
    )
    static_steps: list[int] | None = Field(
        default=None, min_length=1, max_length=128,
        description="Export precisely these committed global steps, including optimization frames without physical time.",
    )
    event_clip_max_frames: int | None = Field(
        default=None,
        ge=2,
        le=512,
        description="Export contiguous geometry clips for selected events within this total frame budget.",
    )

    @model_validator(mode="after")
    def check_bins(self) -> SelectionOptions:
        if self.vasp_species_order is not None and self.static_geometry_format != "vasp":
            raise ValueError("vasp_species_order requires static_geometry_format=vasp")
        if self.static_steps is not None:
            values = self.model_dump(exclude={
                "vasp_species_order", "static_steps", "static_geometry_format", "converged_only",
                "max_frames", "max_export_bytes",
            })
            defaults = type(self).model_construct().model_dump(include=set(values))
            if self.static_geometry_format is None or defaults != values:
                raise ValueError("static_steps requires static_geometry_format and excludes sampling options")
            if (len(set(self.static_steps)) != len(self.static_steps)
                    or any(not -(2**63) <= step <= 2**63 - 1 for step in self.static_steps)
                    or (self.max_frames is not None and len(self.static_steps) > self.max_frames)):
                raise ValueError("static_steps must be unique and within the frame and step limits")
        if self.pair_event is not None and self.interface_event is not None:
            raise ValueError("choose one pair or interface event filter")
        witnesses = self.interface_event_witnesses
        if witnesses is not None:
            if self.interface_event is None:
                raise ValueError("interface event witnesses require a primary interface event")
            kinds = {
                self.interface_event.kind,
                *(condition.kind for condition in witnesses.conditions),
            }
            if len(kinds) != 1 + len(witnesses.conditions):
                raise ValueError("primary and witness interface events must have distinct kinds")
            if "proton_transfer" in kinds and (
                self.interface is None or not self.interface.hydrogen_atoms
            ):
                raise ValueError(
                    "proton transfer requires interface oxygen and hydrogen selections"
                )
        if (
            (self.include_event_background or self.stratify_event_phase)
            and self.pair_event is None
            and self.interface_event is None
        ):
            raise ValueError("event phase or background requires an event filter")
        if (
            self.event_clip_max_frames is not None
            and self.pair_event is None
            and self.interface_event is None
        ):
            raise ValueError("event clips require a pair or interface event filter")
        if (
            self.interface_event is not None
            and self.interface_event.kind == "proton_transfer"
            and (self.interface is None or not self.interface.hydrogen_atoms)
        ):
            raise ValueError("proton transfer requires interface oxygen and hydrogen selections")
        if self.minimum_environment_distance_angstrom is not None and (
            self.local_environment is None or self.max_frames is None
        ):
            raise ValueError("environment diversity requires local_environment and max_frames")
        if self.edges and (
            len(self.edges) < 2
            or any(a >= b for a, b in zip(self.edges, self.edges[1:], strict=False))
        ):
            raise ValueError("edges must contain at least two strictly increasing boundaries")
        if (
            self.observable
            in {"interface_oxygen_count", "interfacial_water_count", "surface_coordination_sum"}
            and not self.interface
        ):
            raise ValueError("the selected observable requires interface options")
        return self
