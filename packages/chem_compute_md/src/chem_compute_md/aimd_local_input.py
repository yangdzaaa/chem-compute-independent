"""Generate fixed-file CP2K Quickstep and QE PWscf inputs for small periodic jobs."""

import io
import re
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.data import atomic_numbers
from ase.geometry import find_mic
from ase.io.espresso import write_espresso_in
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from .aimd_qe_checkpoint import RY_TIME_FS

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
RunId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
PathText = Annotated[str, Field(min_length=1, max_length=4096)]
Vector = tuple[float, float, float]
Species = Annotated[str, Field(pattern=r"^[A-Z][a-z]?$")]
Cp2kName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_+().-]{0,63}$")]


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Artifact(Parameters):
    path: PathText
    sha256: Digest


class Geometry(Parameters):
    symbols: list[Species] = Field(min_length=1, max_length=32)
    positions_angstrom: list[Vector] = Field(min_length=1, max_length=32)
    cell_angstrom: tuple[Vector, Vector, Vector]

    periodic_boundary_flags: list[StrictBool] | None = Field(
        default=None, min_length=3, max_length=3, exclude_if=lambda value: value is None,
        description="Physical sampling axes a,b,c for QE single points or fixed-cell relaxation. Supercell remains 3D periodic.",
    )

    def atoms(self):
        cell = np.asarray(self.cell_angstrom)
        positions = np.asarray(self.positions_angstrom)
        if len(positions) != len(self.symbols) or any(
            not atomic_numbers.get(symbol) for symbol in self.symbols
        ):
            raise ValueError("one valid element and position are required per atom")
        lengths = np.linalg.svd(cell, compute_uv=False)
        if lengths[-1] < 2 or lengths[0] > 45 or np.linalg.det(cell) <= 0:
            raise ValueError(
                "require a right-handed cell with principal lengths within 2-45 angstrom"
            )
        fractional = np.linalg.solve(cell.T, positions.T).T
        if not np.all(np.abs(fractional) < 10):
            raise ValueError("use coordinates within ten lattice translations of the origin")
        left, right = np.triu_indices(len(positions), 1)
        if len(left) and min(find_mic(positions[right] - positions[left], cell)[1]) < 0.3:
            raise ValueError("initial atoms are closer than 0.3 angstrom under PBC")
        return Atoms(self.symbols, positions=positions, cell=cell, pbc=True)


class Cp2kSpecies(Parameters):
    basis: Cp2kName
    potential: Annotated[str, Field(pattern=r"^GTH-PBE(?:-q[1-9][0-9]?)?$")]


class Cp2k(Parameters):
    engine: Literal["cp2k"]
    basis: Artifact
    potential: Artifact
    kinds: dict[Species, Cp2kSpecies] = Field(min_length=1, max_length=16)
    cutoff_ry: float = Field(ge=80, le=600)
    relative_cutoff_ry: float = Field(ge=20, le=100)


class QeSpecies(Parameters):
    potential: Artifact
    mass_amu: float = Field(gt=0, le=300)


Mesh = Annotated[
    list[Annotated[int, Field(strict=True, ge=1, le=2**31 - 1)]], Field(min_length=3, max_length=3)
]


class VaspRegularGrid(Parameters):
    """Explicit copy of vasp_validate_input_set.input_settings.kpoints, not an implicit file lookup."""

    mesh: Mesh
    centering: Literal["Gamma", "Monkhorst"]
    shift: list[Annotated[float, Field(strict=True)]] = Field(min_length=3, max_length=3)


class QeSampling(Parameters):
    """PWscf INPUT_PW K_POINTS automatic: offsets are in half grid steps."""

    kpoints: Mesh | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="QE single point or fixed-cell relaxation: a*, b*, c* divisions before symmetry.",
    )
    kpoints_strategy: Literal["gamma", "gamma-only", "monkhorst-pack"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="An explicit mesh defaults to Gamma-centered. Omit both fields for Gamma only.",
    )

    vasp_kpoints: VaspRegularGrid | None = Field(
        default=None, exclude_if=lambda value: value is None,
        description="Instead of kpoints and kpoints_strategy, copy the validated regular mesh, "
                    "centering and shift in grid steps. QE automatic supports half-step multiples only.",
    )

    def sampling(self, flags: list[bool] | None) -> dict:
        mesh = self.kpoints
        strategy = self.kpoints_strategy
        shift = [0.0] * 3
        if grid := self.vasp_kpoints:
            if mesh is not None or strategy is not None:
                raise ValueError("choose vasp_kpoints or native QE sampling, not both")
            mesh, shift = grid.mesh, grid.shift
            strategy = "monkhorst-pack" if grid.centering == "Monkhorst" else "gamma"
            if any(s % 0.5 for s in shift):
                raise ValueError("VASP shift not representable by QE automatic half-grid offsets")
        if mesh is None:
            if strategy in ("gamma", "monkhorst-pack") or (flags and not all(flags)):
                raise ValueError("supply explicit kpoints for a mesh or reduced periodicity")
            mesh = [1, 1, 1]
            strategy = "gamma-only"
        if strategy == "gamma-only" and mesh != [1, 1, 1]:
            raise ValueError("gamma_only_requires_1x1x1_zero_shift_use_gamma_for_mesh")
        if flags:
            for axis, active, count, s in zip("abc", flags, mesh, shift, strict=True):
                if not active and (count != 1 or s != 0):
                    raise ValueError(f"vacuum_axis_{axis}_requires_one_point_zero_shift")
        # PWscf kpoint_grid uses default Fortran integers for nk1*nk2*nk3.
        full_grid_points = mesh[0] * mesh[1] * mesh[2]
        if full_grid_points > 2**31 - 1:
            raise ValueError("QE full grid exceeds the signed 32-bit indexing range")
        # Conventional MP is shifted relative to Gamma on even divisions only.
        # VASP Wiki KPOINTS: add s_i to (1-N_i)/2 for MP, to zero for Gamma.
        # QE INPUT_PW sk_i is the total displacement in half steps modulo one step.
        offsets = [
            int(strategy == "monkhorst-pack" and n % 2 == 0) ^ int(s % 1 != 0)
            for n, s in zip(mesh, shift, strict=True)
        ]
        return dict(
            strategy=strategy or "gamma", mesh=mesh, offsets=offsets,
            **({"vasp_kpoints": grid.model_dump(mode="json"), "nosym": True} if grid else {}),
            full_grid_points=full_grid_points,
            card="gamma" if strategy == "gamma-only" else "automatic",
        )


class Qe(QeSampling):
    engine: Literal["qe"]
    kinds: dict[Species, QeSpecies] = Field(min_length=1, max_length=16)
    cutoff_ry: float = Field(ge=10, le=100)
    density_cutoff_ry: float = Field(ge=40, le=400)
    fixed_atom_indices_1based: list[Annotated[int, Field(strict=True, ge=1)]] | None = Field(
        default=None, min_length=1, max_length=31, exclude_if=lambda value: value is None,
        description="QE fixed-cell optimization only: explicitly freeze whole ATOMIC_POSITIONS rows "
                    "(1-based, if_pos=0 0 0). Other atoms are mobile. No inferred or partial masks.",
    )
    gaussian_smearing_ry: float | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None,
        description="QE single point only: explicit Gaussian occupation width (degauss in Ry). "
                    "Omit for fixed occupations. The smeared energy is not a zero-width total.",
    )


class Protocol(Parameters):
    method: Annotated[Cp2k | Qe, Field(discriminator="engine")]
    expected_version: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,39}$")]
    method_ref: Annotated[str, Field(min_length=1, max_length=128)]
    geometry: Geometry
    task: Literal["single_point", "md", "optimization"]
    ensemble: Literal["NVE", "NVT"] = "NVE"
    thermostat: Literal["none", "csvr", "nose_hoover", "berendsen"] = "none"
    thermostat_tau_fs: float | None = Field(
        default=None,
        gt=0,
        le=1e6,
        description="CP2K NVT relaxation time in fs (100 fs if omitted).",
    )
    steps: int | None = Field(default=None, ge=1, le=20)
    timestep_fs: float | None = Field(default=None, ge=0.1, le=1)
    temperature_k: float | None = Field(default=None, gt=0, le=1000)
    initial_velocities_angstrom_fs: list[Vector] | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        exclude_if=lambda value: value is None,
        description="Ordered Cartesian initial velocities for reproducible fixed-cell QE NVE.",
    )
    timeout_seconds: int = Field(default=90, ge=1, le=180)

    @model_validator(mode="after")
    def task_parameters(self):
        if self.method.engine == "qe" and self.method.gaussian_smearing_ry is not None and self.task != "single_point":
            raise ValueError("Gaussian smearing requires a QE single point")
        flags = self.geometry.periodic_boundary_flags
        if self.method.engine == "qe" and (fixed := self.method.fixed_atom_indices_1based):
            if self.task != "optimization":
                raise ValueError("fixed atoms require QE optimization")
            count = len(self.geometry.symbols)
            if len(set(fixed)) != len(fixed) or max(fixed) > count or len(fixed) >= count:
                raise ValueError("choose distinct in-range fixed atoms and leave at least one mobile atom")
        if self.task in ("single_point", "optimization") and self.method.engine == "qe":
            self.method.sampling(flags)
        elif flags is not None or (self.method.engine == "qe" and (
            self.method.kpoints is not None or self.method.kpoints_strategy is not None
            or self.method.vasp_kpoints is not None
        )):
            raise ValueError("explicit sampling requires a QE single point or fixed-cell optimization")
        if (self.task == "single_point") != (self.steps is None):
            raise ValueError("supply steps for MD or optimization only")
        if (self.timestep_fs is None) != (self.task != "md"):
            raise ValueError("supply timestep_fs for MD only")
        if (self.temperature_k is None) != (self.task != "md"):
            raise ValueError("supply temperature_k for MD only")
        if self.task != "md" and (self.ensemble != "NVE" or self.thermostat != "none"):
            raise ValueError("ensemble and thermostat apply only to MD")
        if self.ensemble == "NVE" and self.thermostat != "none":
            raise ValueError("NVE cannot declare a thermostat")
        if self.ensemble == "NVT" and self.thermostat == "none":
            raise ValueError("NVT requires an explicit thermostat")
        if self.thermostat_tau_fs is not None and self.thermostat == "none":
            raise ValueError("thermostat_tau_fs requires a thermostat")
        if self.method.engine == "cp2k" and self.thermostat not in {"none", "csvr", "nose_hoover"}:
            raise ValueError("CP2K local AIMD supports only CSVR or Nose-Hoover thermostat evidence")
        if self.method.engine == "qe" and self.thermostat not in {"none", "berendsen"}:
            raise ValueError("QE local AIMD supports only Berendsen thermostat evidence")
        if self.method.engine == "qe" and self.thermostat_tau_fs is not None:
            raise ValueError("QE Berendsen input does not expose a verified thermostat time constant")
        if self.initial_velocities_angstrom_fs is not None and (
            self.task != "md"
            or self.method.engine != "qe"
            or len(self.initial_velocities_angstrom_fs) != len(self.geometry.symbols)
        ):
            raise ValueError("explicit initial velocities require one vector per atom for QE MD")
        if self.initial_velocities_angstrom_fs is not None and self.thermostat != "none":
            raise ValueError("explicit QE velocities cannot be combined with a thermostat")
        return self


def _xyz(row):
    return " ".join(format(value, ".16g") for value in row)


def _cp2k(protocol, atoms):
    method = protocol.method
    kind_text = "\n".join(
        f"    &KIND {symbol}\n      ELEMENT {symbol}\n      BASIS_SET {kind.basis}\n"
        f"      POTENTIAL {kind.potential}\n    &END KIND"
        for symbol, kind in sorted(method.kinds.items())
    )
    a, b, c = map(_xyz, atoms.cell.array)
    coords = "\n".join(f"      {atom.symbol} {_xyz(atom.position)}" for atom in atoms)
    run_type = {"single_point": "ENERGY_FORCE", "md": "MD", "optimization": "GEO_OPT"}[
        protocol.task
    ]
    integrator = ""
    section = run_type
    if protocol.task == "md":
        integrator = (
            f"  &MD\n    ENSEMBLE {protocol.ensemble}\n    STEPS {protocol.steps}\n"
            f"    TIMESTEP [fs] {protocol.timestep_fs}\n    TEMPERATURE {protocol.temperature_k}\n  &END MD\n"
        )
        if protocol.thermostat in {"csvr", "nose_hoover"}:
            thermostat_section = "CSVR" if protocol.thermostat == "csvr" else "NOSE"
            integrator = integrator.replace(
                "  &END MD\n",
                f"    &THERMOSTAT\n      TYPE {thermostat_section}\n      &{thermostat_section}\n"
                f"        TIMECON [fs] {protocol.thermostat_tau_fs or 100}\n"
                f"      &END {thermostat_section}\n    &END THERMOSTAT\n  &END MD\n",
            )
    elif protocol.task == "optimization":
        integrator = (
            f"  &GEO_OPT\n    OPTIMIZER BFGS\n    MAX_ITER {protocol.steps}\n  &END GEO_OPT\n"
        )
    # FORCE_EVAL printing also emits the force at the initial electronic geometry.
    motion = ""
    if integrator:
        motion = (
            "&MOTION\n" + integrator + "  &PRINT\n"
            f"    &TRAJECTORY\n      FORMAT XYZ\n      &EACH\n        {section} 1\n"
            "      &END EACH\n    &END TRAJECTORY\n"
            f"    &FORCES\n      FORMAT XYZ\n      &EACH\n        {section} 1\n"
            "      &END EACH\n    &END FORCES\n  &END PRINT\n&END MOTION\n"
        )
    return f"""&GLOBAL
  PROJECT aimd
  RUN_TYPE {run_type}
  PRINT_LEVEL MEDIUM
&END GLOBAL
&FORCE_EVAL
  METHOD Quickstep
  STRESS_TENSOR ANALYTICAL
  &DFT
    BASIS_SET_FILE_NAME basis.dat
    POTENTIAL_FILE_NAME potential.dat
    &MGRID
      CUTOFF [Ry] {method.cutoff_ry}
      REL_CUTOFF [Ry] {method.relative_cutoff_ry}
    &END MGRID
    &SCF
      SCF_GUESS ATOMIC
      MAX_SCF 60
      EPS_SCF 1.0E-6
    &END SCF
    &XC
      &XC_FUNCTIONAL PBE
      &END XC_FUNCTIONAL
    &END XC
  &END DFT
  &SUBSYS
    &CELL
      A {a}
      B {b}
      C {c}
      PERIODIC XYZ
    &END CELL
    &COORD
{coords}
    &END COORD
{kind_text}
  &END SUBSYS
  &PRINT
    &FORCES ON
    &END FORCES
    &STRESS_TENSOR ON
    &END STRESS_TENSOR
  &END PRINT
&END FORCE_EVAL
{motion}"""


def _qe(protocol, atoms, *, restart):
    method = protocol.method
    if method.density_cutoff_ry < 4 * method.cutoff_ry:
        raise ValueError("QE density cutoff must be at least four times the wavefunction cutoff")
    calculation = {"single_point": "scf", "md": "md", "optimization": "relax"}[protocol.task]
    control = dict(
        calculation=calculation,
        prefix="aimd",
        pseudo_dir=".",
        outdir="./scratch",
        restart_mode="restart" if restart else "from_scratch",
        tprnfor=True,
        tstress=True,
        disk_io="low",
    )
    ions = {}
    if protocol.steps is not None:
        control["nstep"] = protocol.steps
    if protocol.task == "md":
        control["dt"] = protocol.timestep_fs / RY_TIME_FS
        ions = dict(
            ion_dynamics="verlet",
            ion_temperature=(
                "berendsen" if protocol.thermostat == "berendsen" else "initial"
            ),
            tempw=protocol.temperature_k,
        )
        if protocol.initial_velocities_angstrom_fs is not None:
            ions["ion_temperature"] = "not_controlled"
            if not restart:
                ions["ion_velocities"] = "from_input"
    elif protocol.task == "optimization":
        ions = dict(ion_dynamics="bfgs")
        if fixed := method.fixed_atom_indices_1based:
            # ASE write_espresso_in emits if_pos only for restricted atoms.
            atoms.set_constraint(FixAtoms(indices=[i - 1 for i in fixed]))
    atoms.set_masses([method.kinds[symbol].mass_amu for symbol in atoms.symbols])
    stream = io.StringIO()
    sampling = method.sampling(protocol.geometry.periodic_boundary_flags)
    width = method.gaussian_smearing_ry
    occupation = (dict(occupations="fixed") if width is None else
                  dict(occupations="smearing", smearing="gaussian", degauss=width))
    write_espresso_in(
        stream,
        atoms,
        kpts=sampling["mesh"] if sampling["card"] == "automatic" else None,
        koffset=sampling["offsets"],
        pseudopotentials={symbol: f"{symbol}.upf" for symbol in method.kinds},
        input_data={
            "control": control,
            "system": dict(
                ecutwfc=method.cutoff_ry,
                ecutrho=method.density_cutoff_ry,
                **occupation,
                input_dft="PBE",
                # Preserve the transferred grid, even when a Bravais rotation
                # would add points outside the selected shift or divisions.
                nosym=protocol.task != "single_point" or sampling.get("nosym", False),
            ),
            "electrons": dict(electron_maxstep=60, conv_thr=1e-8),
            "ions": ions,
        },
    )
    text = stream.getvalue()
    if "ion_velocities" in ions:
        velocities = np.asarray(protocol.initial_velocities_angstrom_fs) * RY_TIME_FS / units.Bohr
        rows = [
            f"{atom.symbol} {_xyz(velocity)}"
            for atom, velocity in zip(atoms, velocities, strict=True)
        ]
        text += "\nATOMIC_VELOCITIES\n" + "\n".join(rows) + "\n"
    return text


def render(protocol, *, qe_restart=False):
    atoms = protocol.geometry.atoms()
    method = protocol.method
    if set(method.kinds) != set(atoms.symbols):
        raise ValueError("supply exactly the observed elements in kinds")
    cutoff = method.cutoff_ry if method.engine == "cp2k" else method.density_cutoff_ry
    estimated_modes = atoms.get_volume() * cutoff**1.5 / (6 * np.pi**2 * units.Bohr**3)
    if estimated_modes > 1_000_000:
        raise ValueError("cell volume and cutoff exceed the local reciprocal-space budget")
    if method.engine == "cp2k":
        artifacts = {"basis.dat": method.basis, "potential.dat": method.potential}
        return _cp2k(protocol, atoms), artifacts
    return _qe(protocol, atoms, restart=qe_restart), {
        f"{symbol}.upf": kind.potential for symbol, kind in method.kinds.items()
    }


def validate_artifact(method, name, data):
    if method.engine == "cp2k":
        text = data.decode("utf-8")
        if re.search(r"^[ \t]*@", text, re.M):
            raise ValueError(f"{name} must be self-contained")
        # Match complete element and option tokens, ignoring comments and data rows.
        headers = {
            (parts[0], token.upper())
            for line in text.splitlines()
            if (parts := line.split("#", 1)[0].split()) and parts[0] in method.kinds
            for token in parts[1:]
        }
        attribute = Path(name).stem
        for symbol, kind in method.kinds.items():
            if (symbol, getattr(kind, attribute).upper()) not in headers:
                raise ValueError(f"{name} lacks the declared {attribute} for {symbol}")
        return
    # UPF identifiers can be read from headers without expanding XML entities.
    if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
        raise ValueError(f"{name} must be a self-contained UPF")
    header = data[:16384].decode("utf-8")
    symbol = Path(name).stem
    v2 = re.search(r'<PP_HEADER\b[^>]*\belement\s*=\s*["\']\s*([A-Z][a-z]?)\s*["\']', header)
    v1 = re.search(r"^\s*([A-Z][a-z]?)\s+Element\s*$", header, re.M)
    match = v2 or v1
    if match is None or "<PP_HEADER" not in header or match[1] != symbol:
        raise ValueError(f"{name} does not identify a UPF for {symbol}")
    functional = re.search(r'<PP_HEADER\b[^>]*\bfunctional\s*=\s*["\']([^"\']+)', header)
    if functional is None:
        functional = re.search(
            r"^\s*([^\n]+?)\s+Exchange-Correlation functional\s*$", header, re.M | re.I
        )
    # QE Modules/funct.f90: PBE = sla+pw+pbx+pbc. Public PAW UPFs
    # often use the complete component tuple rather than the short name.
    terms = functional[1].upper().split() if functional else []
    if "PBE" not in terms and terms != ["SLA", "PW", "PBX", "PBC"]:
        raise ValueError(f"{name} must identify a PBE pseudopotential")
