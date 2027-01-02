"""DFT frame identity, label conventions and split checks for potential fitting."""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Annotated, Literal

from chem_compute_core.candidate_eligibility import candidate_exclusion
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)

from chem_compute_ml.candidate_eligibility import is_identifier, verified_identifier
from chem_compute_ml.force_conventions import compatible_force_units, valid_force_vectors

if TYPE_CHECKING:
    import numpy as np
    from ase import Atoms
    from numpy.typing import NDArray

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
GroupName = Annotated[Name, AfterValidator(verified_identifier)]
SHA256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Vector = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
Matrix = tuple[Vector, Vector, Vector]
Voigt = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
AtomIndex = Annotated[int, Field(strict=True, ge=0, lt=128)]


class MlpInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MlpError(ValueError):
    """A domain rejection with a stable error code for callers."""

    def __init__(self, code: str, detail: object = None) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail is not None else code)


class MlpGeometry(MlpInput):
    species: tuple[Name, ...] = Field(min_length=1, max_length=128)
    positions_angstrom: tuple[Vector, ...] = Field(min_length=1, max_length=128)
    cell_angstrom: Matrix
    pbc: tuple[StrictBool, StrictBool, StrictBool]

    def to_ase(self) -> Atoms:
        if not all(self.pbc):
            raise MlpError("full_periodicity_required")
        return self.aimd_archive_atoms()

    def aimd_archive_atoms(self) -> Atoms:
        """Validate a bound label in its original cell, not eligibility for an engine."""
        import numpy as np
        from ase import Atoms
        from ase.data import atomic_numbers

        if len(self.species) != len(self.positions_angstrom):
            raise MlpError("atom_count_mismatch")
        if any(not atomic_numbers.get(symbol) for symbol in self.species):
            raise MlpError("unknown_species")
        if sum(self.pbc) < 2:
            raise MlpError("aimd_archive_requires_bulk_or_surface")
        cell = np.asarray(self.cell_angstrom)
        if np.max(np.abs(cell)) > 150 or np.linalg.det(cell) <= 1e-6 or np.linalg.cond(cell) > 200:
            raise MlpError("invalid_periodic_cell", "requires a right-handed full-rank cell")
        if np.max(np.abs(self.positions_angstrom)) > 1e5:
            raise MlpError("positions_out_of_bounds")
        return Atoms(self.species, positions=self.positions_angstrom, cell=cell, pbc=self.pbc)

    @classmethod
    def from_ase(cls, atoms):
        return cls(
            species=atoms.get_chemical_symbols(),
            positions_angstrom=atoms.positions.tolist(),
            cell_angstrom=atoms.cell.array.tolist(),
            pbc=atoms.pbc.tolist(),
        )


class QeSmearingContract(MlpInput):
    """Input width in Ry, never inferred from the method name or rounded output."""

    kind: Literal["gaussian"]
    degauss_ry: Annotated[FiniteFloat, Field(strict=True, gt=0)]


class MlpLabelSource(MlpInput):
    evidence_kind: Literal["synthetic", "replay", "native"]
    source_ref: GroupName
    source_sha256: SHA256
    source_frame_index: Annotated[int, Field(strict=True, ge=0)]
    source_version: GroupName
    method_ref: GroupName
    energy_reference: GroupName
    energy_kind: Literal["total_energy", "free_energy", "sigma_zero_energy"]
    electronic_converged: Literal[True]
    electronic_state: MlpElectronicState | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    origin_trajectory_ref: GroupName | None = Field(default=None, exclude_if=lambda value: value is None)
    qe_smearing_contract: QeSmearingContract | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    upstream_oszicar_sha256: SHA256 | None = Field(default=None, exclude_if=lambda value: value is None)
    upstream_log_sha256: SHA256 | None = Field(default=None, exclude_if=lambda value: value is None)
    upstream_energy_kind: Name | None = Field(default=None, exclude_if=lambda value: value is None)
    upstream_force_source: Name | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    upstream_source_to_label_atom_index: tuple[AtomIndex, ...] | None = Field(
        default=None,
        max_length=128,
        exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def _qe_energy_channel(self):
        if self.qe_smearing_contract is not None and self.energy_kind != "free_energy":
            raise ValueError("qe_smearing_requires_free_energy")
        return self

    @field_validator("electronic_converged", mode="before")
    @classmethod
    def require_converged(cls, value: object) -> Literal[True]:
        if value is not True:
            raise ValueError("electronic_converged must be true")
        return True


class MlpElectronicState(MlpInput):
    charge: Annotated[int, Field(strict=True, ge=-32, le=32)]
    multiplicity: Annotated[int, Field(strict=True, ge=1, le=65)]
    magnetic_state: Literal["unknown", "nonmagnetic", "ferromagnetic", "antiferromagnetic"] = Field(
        default="unknown",
        exclude_if=lambda value: value == "unknown",
    )

    def check_atoms(self, atoms):
        electrons = sum(int(n) for n in atoms.numbers) - self.charge
        if electrons < self.multiplicity - 1 or (electrons + self.multiplicity) % 2 != 1:
            raise MlpError("invalid_charge_multiplicity_for_composition")
        if self.magnetic_state == "nonmagnetic" and self.multiplicity != 1:
            raise MlpError("nonmagnetic_state_requires_singlet")
        if self.magnetic_state in {"ferromagnetic", "antiferromagnetic"}:
            raise MlpError("resolved_magnetic_order_unsupported")


class MlpLabeledFrame(MlpInput):
    frame_id: Name
    parent_id: GroupName
    trajectory_id: GroupName
    metal_group: GroupName | None = Field(default=None, exclude_if=lambda value: value is None)
    rotation_group: GroupName | None = Field(default=None, exclude_if=lambda value: value is None)
    structure_class: Name | None = Field(default=None, exclude_if=lambda value: value is None)
    split: Literal["train", "validation", "test"]
    geometry: MlpGeometry
    source: MlpLabelSource
    energy: FiniteFloat
    energy_unit: Literal["eV", "Ha"]
    forces: tuple[Vector, ...] = Field(min_length=1, max_length=128)
    force_unit: Literal["eV/angstrom", "Ha/bohr"]
    force_basis: Literal["raw"]
    cartesian_move_mask: tuple[tuple[StrictBool, StrictBool, StrictBool], ...] | None = Field(
        default=None, min_length=1, max_length=128, exclude_if=lambda value: value is None,
        description="Geometry order, Cartesian xyz, true means movable. Missing means unrecorded. Never mask raw labels.",
    )
    sample_weight: Annotated[FiniteFloat, Field(gt=0, le=100)] = Field(
        default=1.0,
        exclude_if=lambda value: value == 1.0,
    )
    # Source index -> geometry index. Ordered receipts can omit the identity permutation.
    label_to_geometry: tuple[AtomIndex, ...] | None = Field(default=None, max_length=128)
    force_species: tuple[Name, ...] | None = Field(default=None, max_length=128)
    # xx, yy, zz, yz, xz, xy. GPa and kbar carry an explicit tensile/pressure convention.
    stress: Voigt | None = None
    stress_unit: Literal["eV/angstrom^3", "GPa", "kbar"] | None = None
    stress_sign: Literal["tensile_positive", "pressure_positive"] | None = None

    @model_validator(mode="after")
    def _mask_size(self):
        if self.cartesian_move_mask is not None and len(self.cartesian_move_mask) != len(self.geometry.species):
            raise MlpError("move_mask_atom_count_mismatch")
        return self

    @field_validator("forces", mode="before")
    @classmethod
    def _numeric_forces(cls, values: object) -> object:
        if not isinstance(values, (tuple, list)):
            import numpy as np

            if isinstance(values, np.ndarray):
                values = values.tolist()
        if not valid_force_vectors(values):
            raise MlpError("invalid_force_component")
        return values


class FrameBinding(MlpInput):
    frame_id: Name
    parent_id: GroupName
    trajectory_id: GroupName
    split: Literal["train", "validation", "test"]
    source: MlpLabelSource
    metal_group: GroupName | None = None
    rotation_group: GroupName | None = None
    structure_class: Name | None = None
    sample_weight: Annotated[FiniteFloat, Field(gt=0, le=100)] = 1.0


def json_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def digest(value: object) -> str:
    return hashlib.sha256(json_bytes(value)).hexdigest()


def _aimd_digest(value):
    # AIMD v1 uses ensure_ascii=True, including for non-ASCII task references.
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def composition(atoms):
    return dict(sorted(Counter(atoms.get_chemical_symbols()).items()))


def _fractional(atoms: Atoms) -> NDArray[np.float64]:
    positions: Callable[[bool], NDArray[np.float64]] = atoms.get_scaled_positions
    return positions(False)


def geometry_key(atoms: Atoms) -> str:
    """Screen same cells/positions up to atom permutation, rounding and PBC images."""
    scaled = _fractional(atoms)
    # Rounding can place a wrapped coordinate on the unit boundary.
    wrapped = ((scaled % 1).round(7) % 1).tolist()
    return digest(
        [
            atoms.cell.array.round(7).tolist(),
            sorted(zip(atoms.numbers.tolist(), wrapped, strict=True)),
        ]
    )


def split_geometry_key(atoms: Atoms) -> str:
    """Match rigidly rotated or translated periodic geometries in the same lattice basis."""
    return _basis_key(atoms, _fractional(atoms), atoms.cell.array)


def cyclic_geometry_keys(atoms: Atoms) -> Iterator[str]:
    """Query the two other right-handed axis orders without changing stored keys.

    If A' = P A, then fractional row vectors transform as s' = s P.T.
    Rotate cell rows and fractional columns together; never rotate just the motif.
    """
    scaled = _fractional(atoms)
    for axes in ([1, 2, 0], [2, 0, 1]):
        yield _basis_key(atoms, scaled[:, axes], atoms.cell.array[axes])


def overlaps_geometry(atoms: Atoms, keys: set[str]) -> bool:
    return split_geometry_key(atoms) in keys or not keys.isdisjoint(cyclic_geometry_keys(atoms))


def _basis_key(
    atoms: Atoms, scaled: NDArray[np.float64], cell: NDArray[np.float64], *, surface: bool = False,
) -> str:
    import numpy as np

    numbers = atoms.numbers.tolist()
    counts = Counter(numbers)
    anchor_species = min(counts, key=lambda number: (counts[number], number))

    def representative(origin: NDArray[np.float64]) -> list[tuple[int, list[float]]]:
        if surface:
            delta = scaled - origin
            delta[:, atoms.pbc] %= 1
            delta = delta.round(7)
            delta[:, atoms.pbc] %= 1
            delta[delta == 0] = 0.0
            return sorted(zip(numbers, delta.tolist(), strict=True))
        wrapped = (((scaled - origin) % 1).round(7) % 1).tolist()
        return sorted(zip(numbers, wrapped, strict=True))

    origins = [i for i, number in enumerate(numbers) if number == anchor_species]
    if not surface and len(origins) >= 8:
        # A representative starts with the lowest atomic number, then x,y,z.
        # Ignore the common (0, 0, 0) anchor if it is in that first species.
        # Only tied minima can still win the full lexicographic comparison.
        first = min(counts)
        tied = None
        for axis in range(3):
            delta = scaled[atoms.numbers == first, axis] - scaled[origins, axis, None]
            delta %= 1
            delta.round(7, out=delta)
            delta %= 1
            if tied is not None:
                delta[~tied] = np.inf
            elif first == anchor_species:
                np.fill_diagonal(delta, np.inf)
            tied = delta == delta.min()
            if np.count_nonzero(tied) == 1:
                break
        assert tied is not None
        origins = np.asarray(origins)[tied.any(axis=1)].tolist()
    canonical = min(representative(scaled[i]) for i in origins)
    gram = np.round(cell @ cell.T, 7)
    gram[gram == 0] = 0.0
    return digest(["rigid_motion_invariant", gram.tolist(), canonical])


def completion_geometry_key(content: bytes) -> str:
    """One explicit-PBC source per sparse subject, not a training frame or energy label."""
    from ase.io.extxyz import key_val_str_to_dict, read_extxyz

    text, _ = _extxyz_selection(content.decode("utf-8"), 1, None)
    header = text.lstrip().splitlines()[1]
    if "pbc" not in key_val_str_to_dict(header):
        raise ValueError("completion_extxyz_requires_explicit_pbc")
    atoms = next(read_extxyz(io.StringIO(text), index=0))
    geom = MlpGeometry.from_ase(atoms)
    geom.aimd_archive_atoms()
    key = _basis_key(atoms, _fractional(atoms), atoms.cell.array, surface=not all(geom.pbc))
    return digest([geom.pbc, key])


def frame_from_force_reference(
    reference, *, source, energy_ev, frame_id, parent_id, trajectory_id, split
):
    """Adapt a same-frame upstream raw force receipt (e.g. VASP ionic-health).

    The caller binds the energy and convergence of that same ionic frame in source.
    A force-only receipt has no energy and cannot establish that binding itself.
    """
    if reference.get("force_basis") != "raw":
        raise MlpError("raw_force_reference_required")
    if not compatible_force_units(reference):
        raise MlpError("force_unit_conflict")
    return MlpLabeledFrame.model_validate(
        {
            "frame_id": frame_id,
            "parent_id": parent_id,
            "trajectory_id": trajectory_id,
            "split": split,
            "source": source,
            "geometry": reference.get("geometry"),
            "energy": energy_ev,
            "energy_unit": "eV",
            "forces": reference.get("forces_ev_per_angstrom"),
            "force_unit": "eV/angstrom",
            "force_basis": "raw",
        }
    ).model_dump(mode="json")


def frame_from_vasp_ionic_health(health, *, source, frame_id, parent_id, trajectory_id, split):
    """Use the VASP ionic-health v1 first-step TOTEN and raw forces together."""
    metadata = MlpLabelSource.model_validate(source)
    if (
        health.get("schema_version") != "vasp.ionic-health.v1"
        or metadata.source_version != "vasp.ionic-health.v1"
        or metadata.source_frame_index != 0
        or metadata.energy_kind != "free_energy"
    ):
        raise MlpError("vasp_first_frame_free_energy_binding_required")
    reference = health.get("first_force_reference")
    frames = [
        row
        for segment in health.get("segments", ())
        for row in segment["frames"]
        if row.get("step") == 1 and row.get("ionic_iteration") == 1
    ]
    if (
        reference is None
        or len(frames) != 1
        or frames[0].get("scf_converged") is not True
        or frames[0].get("free_energy_ev") is None
    ):
        raise MlpError("same_frame_vasp_energy_or_forces_missing")
    return frame_from_force_reference(
        reference,
        source=metadata,
        energy_ev=frames[0]["free_energy_ev"],
        frame_id=frame_id,
        parent_id=parent_id,
        trajectory_id=trajectory_id,
        split=split,
    )


def _ase_label_properties(line):
    import numpy as np
    from chem_compute_core.project_structure_declarations import xyz_header

    # Validate declarations before ASE can overwrite duplicate metadata or
    # silently interpret non-Cartesian coordinates and non-Å units as Å.
    info = xyz_header(line)
    # ASE 3.29 set_calc_and_arrays keeps only the upper triangle on conversion
    # to Voigt form. Check the tensor while both triangles still exist.
    if "stress" in info:
        stress = np.asarray(info["stress"], dtype=float)
        if stress.shape == (3, 3) and not np.allclose(stress, stress.T, rtol=0, atol=1e-10):
            raise MlpError("nonsymmetric_extxyz_stress")
    conventions = {
        "energy_unit": {"ev"},
        "force_unit": {"ev/angstrom", "ev/a", "ev/ang", "evangstrom^-1"},
        "force_basis": {"raw"},
    }
    if "stress" in info or "MACE_stress" in info:
        conventions.update(
            stress_unit={"ev/angstrom^3", "ev/a^3", "ev/ang^3", "evangstrom^-3"},
            stress_sign={"tensile_positive"},
        )
    for key in ("energy", "force", "stress"):
        if f"{key}_unit" in conventions:
            conventions[f"{key}_units"] = conventions[f"{key}_unit"]
    # ExtXYZ names the array "forces"; writers may use that literal prefix.
    # Check every supplied declaration, not just the first matching spelling.
    conventions["forces_unit"] = conventions["forces_units"] = conventions["force_unit"]
    # scf is the native AIMD frame spelling. Do not confuse it with the
    # source_scf of an earlier trajectory that supplied only the geometry.
    conventions.update(scf={"converged"}, scf_status={"converged"}, electronic_converged={"true", "1"})
    for key, allowed in conventions.items():
        if key in info:
            value = str(info[key]).casefold().replace(" ", "").replace("å", "angstrom")
            if value.replace("³", "^3").replace("**", "^") not in allowed:
                raise MlpError("extxyz_label_convention_mismatch", key)
    return info


def check_label_binding(info: Mapping[str, object], binding: Mapping[str, object]) -> None:
    """Do not turn a failed calculation or a held-out rotation into training data."""
    if reason := candidate_exclusion(info, allow_holdout=binding["split"] != "train"):
        raise MlpError("label_ineligible", reason)
    for key in ("parent_id", "parent_ref", "trajectory_id", "rotation_group", "metal_group", "split"):
        field = "parent_id" if key == "parent_ref" else key
        if key in info and str(info[key]) != binding.get(field):
            raise MlpError("label_binding_mismatch", key)


def check_extxyz_state(info: Mapping[str, object], source: MlpLabelSource) -> None:
    """Compare declared frame state only. Never infer it from partial charges or spin."""
    state = source.electronic_state
    for key in ("charge", "multiplicity", "magnetic_state"):
        if key not in info:
            continue
        if state is None:
            raise MlpError("extxyz_electronic_state_binding_required", key)
        if str(info[key]) != str(getattr(state, key)):
            raise MlpError("extxyz_electronic_state_mismatch", key)


def _extxyz_qe_smearing(info, source):
    """Read both members of the declared QE pair or neither. Never impute a width."""
    if "qe_smearing" not in info and "qe_degauss_ry" not in info:
        if source.qe_smearing_contract is not None:
            raise MlpError("extxyz_qe_smearing_missing")
        return None
    import numpy as np

    kind = str(info.get("qe_smearing", "")).casefold()
    width = info.get("qe_degauss_ry")
    if (kind not in ("gauss", "gaussian") or isinstance(width, bool)
            or not isinstance(width, (float, int, np.floating, np.integer))
            or not np.isfinite(width) or width <= 0):
        raise MlpError("invalid_extxyz_qe_smearing")
    if source.energy_kind != "free_energy":
        raise MlpError("qe_smearing_requires_free_energy")
    contract = QeSmearingContract(kind="gaussian", degauss_ry=float(width))
    if source.qe_smearing_contract is not None and source.qe_smearing_contract != contract:
        raise MlpError("extxyz_qe_smearing_mismatch")
    return contract.model_dump()


def _check_extxyz_provenance(info, binding):
    check_label_binding(info, binding.model_dump())
    # Legacy blind pages (and writers retaining only their required join key)
    # have no label_status. The digest names the held-out *reference*, not the
    # energy/forces an ASE predictor has since attached to this geometry.
    if "label_status" not in info and str(info.get("label_digest", "")).startswith("sha256:"):
        raise MlpError("extxyz_label_provenance_mismatch", "label_digest")
    if info.get("label_status", "labeled") not in ("labeled", "ok", "converged"):
        raise MlpError("extxyz_label_provenance_mismatch", "label_status")
    source = binding.source
    check_extxyz_state(info, source)
    expected = {
        "aimd_frame_id": binding.frame_id,
        "origin_trajectory_ref": source.origin_trajectory_ref,
        "method_ref": source.method_ref,
        "source_version": source.source_version,
        "energy_reference": source.energy_reference,
        "dft_source_kind": "native_output" if source.evidence_kind == "native" else source.evidence_kind,
        "energy_kind": source.energy_kind,
    }
    if "aimd_binding_sha256" in info:
        # Preserve optional MLP-only annotations, such as electronic_state and
        # sample_weight. Only the fields published by MD are part of this pin.
        expected["aimd_binding_sha256"] = _aimd_digest(binding.model_dump(include={
            "frame_id": True, "parent_id": True, "trajectory_id": True, "split": True,
            "source": {
                "evidence_kind", "source_ref", "source_frame_index", "source_version",
                "electronic_converged", "origin_trajectory_ref", "method_ref",
                "energy_kind", "energy_reference",
            },
        }))
    for key, value in expected.items():
        if key in info and str(info[key]) != value:
            raise MlpError("extxyz_label_provenance_mismatch", key)


def labeled_frames_from_extxyz(
    text, expected_sha256, bindings, *, select_by_source_index=False, energy_channels=None,
):
    """Read ASE extxyz labels with explicit per-frame provenance and canonical ASE units.

    The source digest binds the UTF-8 document. Use per-cell energy (explicit
    free_energy for that channel when present), raw forces and ASE tensile-positive stress.
    A single file belongs to one split. Geometry-only trajectory exports lack
    the label fields and are rejected here.
    """
    import numpy as np
    from ase.io.extxyz import XYZError, read_extxyz
    from ase.stress import full_3x3_to_voigt_6_stress

    if not isinstance(text, str) or len(text) > 8_000_000 or not 1 <= len(bindings) <= 128:
        raise MlpError("extxyz_size_or_frame_count_out_of_range")
    if hashlib.sha256(text.encode()).hexdigest() != expected_sha256:
        raise MlpError("extxyz_digest_mismatch")
    metadata = [FrameBinding.model_validate(binding) for binding in bindings]
    if len({binding.split for binding in metadata}) != 1:
        raise MlpError("cross_split_source_leakage")
    indices = [row.source.source_frame_index for row in metadata]
    if select_by_source_index and indices != sorted(set(indices)):
        raise MlpError("extxyz_indices_must_be_unique_and_increasing")
    masks: list[list[list[bool]] | None] = []
    text, _ = _extxyz_selection(text, len(metadata), set(indices) if select_by_source_index else None, masks=masks)
    try:
        parsed = list(read_extxyz(
            io.StringIO(text), index=slice(None), properties_parser=_ase_label_properties
        ))
    except MlpError:
        raise
    except (XYZError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise MlpError("invalid_extxyz", str(exc)) from exc
    if len(parsed) != len(metadata):
        raise MlpError("extxyz_frame_count_mismatch")
    frames = []
    for index, (atoms, binding) in enumerate(zip(parsed, metadata, strict=True)):
        if (
            (not select_by_source_index and binding.source.source_frame_index != index)
            or binding.source.source_sha256 != expected_sha256
        ):
            raise MlpError("extxyz_frame_provenance_mismatch", binding.frame_id)
        results = atoms.calc.results if atoms.calc else {}
        # ASE VASP exports can contain BOTH sigma->0 energy and force-consistent
        # free_energy. Preserve single-channel AIMD exports bound via energy_kind.
        free = binding.source.energy_kind == "free_energy"
        channel = "free_energy" if free and "free_energy" in results else "energy"
        if channel not in results or "forces" not in results:
            raise MlpError("extxyz_energy_or_raw_forces_missing", binding.frame_id)
        _check_extxyz_provenance(atoms.info, binding)
        if free:
            for key in ("free_energy_unit", "free_energy_units"):
                if key in atoms.info and str(atoms.info[key]).casefold().replace(" ", "") != "ev":
                    raise MlpError("extxyz_label_convention_mismatch", key)
        for basis in (("energy_basis", "free_energy_basis") if free else ("energy_basis",)):
            value = str(atoms.info.get(basis, "")).casefold().replace("-", "_").replace(" ", "_")
            if value in {"atom", "per_atom", "peratom"}:
                raise MlpError("extxyz_label_convention_mismatch", basis)
        stress_options = {}
        if "stress" in results:
            stress = np.asarray(results["stress"])
            if stress.shape == (3, 3):
                if not np.allclose(stress, stress.T, rtol=0, atol=1e-10):
                    raise MlpError("nonsymmetric_extxyz_stress", binding.frame_id)
                stress = full_3x3_to_voigt_6_stress(stress)
            stress_options = {
                "stress": stress.tolist(),
                "stress_unit": "eV/angstrom^3",
                "stress_sign": "tensile_positive",
            }
        metadata_row = binding.model_dump()
        if smearing := _extxyz_qe_smearing(atoms.info, binding.source):
            metadata_row["source"]["qe_smearing_contract"] = smearing
        # A trajectory split into separate ASE files no longer shares a file
        # digest. Preserve its declared mother alongside each segment ID.
        if "source_trajectory_id" in atoms.info:
            mother = atoms.info["source_trajectory_id"]
            if (
                not is_identifier(mother) or len(mother) > 512
                or binding.source.origin_trajectory_ref not in (None, mother)
            ):
                raise MlpError("extxyz_label_provenance_mismatch", "source_trajectory_id")
            metadata_row["source"]["origin_trajectory_ref"] = mother
        frame = MlpLabeledFrame(
            **metadata_row,
            geometry=MlpGeometry.from_ase(atoms),
            cartesian_move_mask=masks[index],
            energy=results[channel],
            energy_unit="eV",
            forces=results["forces"].tolist(),
            force_basis="raw",
            force_unit="eV/angstrom",
            **stress_options,
        )
        canonical_labels(frame)
        frames.append(frame.model_dump(mode="json"))
        if energy_channels is not None:
            energy_channels[binding.frame_id] = (channel, results.get("energy"))
    return frames


def review_extxyz_labels(entries, items, source_sha256, raw):
    """Replay a pinned page by original index. Never infer a defect from a receipt's age."""
    if not items:
        raise MlpError("empty_ase_review_page")
    bindings = []
    for item in items:
        row = entries[item["frame_id"]]["frame"]
        if digest(row) != item["label_sha256"]:
            raise MlpError("mlp_dataset_label_pin_mismatch", item["frame_id"])
        if row["source"]["source_sha256"] != source_sha256:
            raise MlpError("ase_review_requires_matching_source", item["frame_id"])
        bindings.append({k: row[k] for k in FrameBinding.model_fields if k in row})
    bindings.sort(key=lambda r: r["source"]["source_frame_index"])
    channels = {}
    checked = labeled_frames_from_extxyz(
        raw.decode("utf-8"), source_sha256, bindings, select_by_source_index=True, energy_channels=channels,
    )
    by_id = {row["frame_id"]: row for row in checked}
    changed = []
    for item in items:
        key = item["frame_id"]
        stored = entries[key]["frame"]
        fresh = by_id[key]
        channel, ordinary = channels[key]
        reason = "match"
        context = dict(fresh, energy=stored["energy"])
        if "cartesian_move_mask" not in stored and context.pop("cartesian_move_mask", None) is not None:
            reason = "stored_frame_missing_cartesian_move_mask"
        if digest(context) != item["label_sha256"]:
            reason = "other_label_or_context_changed"
        elif fresh["energy"] != stored["energy"]:
            reason = ("matches_energy_instead_of_free_energy"
                      if channel == "free_energy" and stored["energy"] == ordinary else "energy_mismatch")
        if reason != "match":
            changed.append(key)
        item["ase_review"] = dict(
            status=reason, energy_kind=fresh["source"]["energy_kind"], source_column=channel,
            stored_energy=stored["energy"], stored_unit=stored["energy_unit"], source_energy_ev=fresh["energy"],
            replayed_label_sha256=digest(fresh),
            **({"source_cartesian_move_mask": fresh["cartesian_move_mask"]} if "cartesian_move_mask" in fresh else {}),
        )
    return dict(
        status="review_required" if changed else "match", changed_frame_ids=changed,
        source_sha256=source_sha256, checked=len(items),
        scope="Selected page and declared source only. No dataset edits, model verification or source authentication.",
    )


def _move_mask(block: str) -> list[list[bool]] | None:
    """Validate before ASE can turn malformed logical tokens into frozen axes."""
    if "move_mask" not in block.lower():
        return None
    from chem_compute_core.project_structure_declarations import xyz_header
    from chem_compute_core.project_structure_io import _check_xyz_columns

    lines = block.splitlines()
    header = xyz_header(lines[1])
    _check_xyz_columns(lines, header)  # normalizes logical tokens to T/F
    columns = str(header.get("Properties", "")).split(":")
    offset = 0
    for i in range(0, len(columns) - 2, 3):
        width = int(columns[i + 2])
        if columns[i] == "move_mask":
            if header.get("mask_basis", "cartesian") != "cartesian":
                raise MlpError("extxyz_move_mask_requires_cartesian_basis")
            return [[v == "T" for v in row.split()[offset:offset + width]] * (3 // width) for row in lines[2:]]
        offset += width
    return None


def _extxyz_selection(
    text: str, expected_frames: int, indices: set[int] | None, *, allow_short: bool = False,
    masks: list[list[list[bool]] | None] | None = None,
) -> tuple[str, int]:
    """Bound allocations for every frame and pass only complete requested blocks to ASE."""
    selected: list[str] = []
    stream = io.StringIO(text)
    frame_count = 0
    for header in stream:
        if not header.strip():
            continue
        try:
            n = int(header.strip())
        except ValueError as exc:
            raise MlpError("invalid_extxyz_atom_count") from exc
        if not 1 <= n <= 128:
            raise MlpError("extxyz_atom_count_out_of_range")
        start = stream.tell() - len(header)
        for _ in range(n + 1):  # comment and Cartesian atom rows
            if not stream.readline():
                raise MlpError("truncated_extxyz_frame")
        if masks is not None and (indices is None or frame_count in indices):
            masks.append(_move_mask(text[start:stream.tell()]))
        if indices is not None and frame_count in indices:
            selected.append(text[start:stream.tell()])
        frame_count += 1
        if indices is None and frame_count > expected_frames:
            raise MlpError("extxyz_frame_count_mismatch")
    if indices is not None:
        if len(selected) != expected_frames:
            raise MlpError("extxyz_source_frame_index_out_of_range")
        return "".join(selected), len(selected)
    if frame_count != expected_frames and not (allow_short and frame_count):
        raise MlpError("extxyz_frame_count_mismatch")
    return text, frame_count


def canonical_labels(frame, *, aimd_archive=False):
    import numpy as np
    from ase import units
    from ase.stress import voigt_6_to_full_3x3_stress

    atoms = frame.geometry.aimd_archive_atoms() if aimd_archive else frame.geometry.to_ase()
    if frame.source.electronic_state is not None:
        frame.source.electronic_state.check_atoms(atoms)
    n = len(atoms)
    mapping = tuple(range(n)) if frame.label_to_geometry is None else frame.label_to_geometry
    if len(frame.forces) != n or sorted(mapping) != list(range(n)):
        raise MlpError("invalid_force_atom_mapping", frame.frame_id)
    if frame.force_species is None and frame.label_to_geometry is not None:
        raise MlpError("mapped_force_species_required", frame.frame_id)
    if frame.force_species is not None and frame.force_species != tuple(
        frame.geometry.species[i] for i in mapping
    ):
        raise MlpError("force_species_mismatch", frame.frame_id)
    forces = np.empty((n, 3))
    forces[list(mapping)] = frame.forces
    if frame.force_unit == "Ha/bohr":
        forces *= units.Hartree / units.Bohr
    energy = frame.energy * (units.Hartree if frame.energy_unit == "Ha" else 1)
    stress = None
    if frame.stress is not None:
        if frame.stress_unit is None or frame.stress_sign is None:
            raise MlpError("stress_unit_and_sign_required", frame.frame_id)
        factor = {"eV/angstrom^3": 1, "GPa": units.GPa, "kbar": 0.1 * units.GPa}
        sign = -1 if frame.stress_sign == "pressure_positive" else 1
        stress = (
            voigt_6_to_full_3x3_stress(np.asarray(frame.stress)) * factor[frame.stress_unit] * sign
        )
    elif frame.stress_unit is not None or frame.stress_sign is not None:
        raise MlpError("stress_values_required", frame.frame_id)
    if not (
        np.isfinite(energy)
        and np.isfinite(forces).all()
        and (stress is None or np.isfinite(stress).all())
    ):
        raise MlpError("nonfinite_converted_label", frame.frame_id)
    return atoms, energy, forces, stress


def mace_label_extxyz(entries, *, omit_labels=False):
    """Write one bounded partition page in the MACE 0.3.16 label convention."""
    from ase.io.extxyz import write_xyz
    from ase.stress import full_3x3_to_voigt_6_stress

    images, missing_stress = [], 0
    for entry in entries:
        frame = MlpLabeledFrame.model_validate(entry["frame"])
        atoms, energy, forces, stress = canonical_labels(frame)
        if frame.cartesian_move_mask is not None:
            import numpy as np

            # ASE silently omits an all-true move_mask. Emit an explicit logical
            # array even in that case, without applying constraints to REF_forces.
            atoms.new_array("cc_move_mask", np.asarray(frame.cartesian_move_mask))
        if frame.source.electronic_state is not None:
            atoms.info.update(frame.source.electronic_state.model_dump(mode="json"))
        if omit_labels:
            atoms.info["label_status"] = "unlabeled"
            atoms.info["label_digest"] = f"sha256:{entry['label_sha256']}"
            images.append(atoms)
            continue
        if smearing := frame.source.qe_smearing_contract:
            atoms.info.update(qe_smearing=smearing.kind, qe_degauss_ry=smearing.degauss_ry)
        atoms.info.update(
            REF_energy=energy,
            config_weight=frame.sample_weight,
            label_digest=f"sha256:{entry['label_sha256']}",
        )
        atoms.new_array("REF_forces", forces)
        if stress is None:
            missing_stress += 1
        else:
            atoms.info["REF_stress"] = full_3x3_to_voigt_6_stress(stress)
        images.append(atoms)
    buffer = io.StringIO()
    if images:
        write_xyz(buffer, images, write_results=False)
    return buffer.getvalue().replace(":cc_move_mask:L:3", ":move_mask:L:3"), missing_stress


def check_qe_widths(widths):
    if len(widths) > 1:
        raise MlpError("incompatible_qe_smearing_contract", {
            "degauss_ry": sorted(w for w in widths if w is not None),
            "undeclared": None in widths,
        })


def check_dataset(frames, *, require_train=True, geometries_in_order=None):
    """Enforce independent parent, trajectory, and source artifacts across splits."""
    splits = {frame.split for frame in frames}
    if require_train and not {"train", "test"} <= splits:
        raise MlpError("train_and_test_splits_required")
    lineage = {label_lineage(frame.source) for frame in frames}
    if len(lineage) != 1:
        check_qe_widths({
            c.degauss_ry if (c := frame.source.qe_smearing_contract) else None for frame in frames
        })
        raise MlpError("incompatible_method_or_energy_reference")
    groups = {}
    frame_ids, source_frames, geometries = set(), set(), {}
    structures = (
        (frame.geometry.to_ase() for frame in frames)
        if geometries_in_order is None
        else geometries_in_order
    )
    # Probing all but the largest partition covers every pair of splits.
    majority = Counter(frame.split for frame in frames).most_common(1)[0][0]
    probes = []
    for frame, atoms in zip(frames, structures, strict=True):
        if frame.frame_id in frame_ids:
            raise MlpError("duplicate_frame_id", frame.frame_id)
        frame_ids.add(frame.frame_id)
        source_frame = (frame.source.source_sha256, frame.source.source_frame_index)
        if source_frame in source_frames:
            raise MlpError("duplicate_source_frame", frame.frame_id)
        source_frames.add(source_frame)
        for kind, key in frame_groups(frame):
            if groups.setdefault((kind, key), frame.split) != frame.split:
                raise MlpError(f"cross_split_{kind}_leakage", key)
        for key in (geometry_key(atoms), split_geometry_key(atoms)):
            if geometries.setdefault(key, frame.split) != frame.split:
                raise MlpError("cross_split_duplicate_geometry", frame.frame_id)
        if frame.split != majority:
            probes.append((frame, atoms))
    for frame, atoms in probes:
        if any(geometries.get(key, frame.split) != frame.split for key in cyclic_geometry_keys(atoms)):
            raise MlpError("cross_split_duplicate_geometry", frame.frame_id)
    return next(iter(lineage)), set(groups), set(geometries)


def label_lineage(source):
    state = source.electronic_state
    base = (
        source.method_ref,
        source.energy_reference,
        source.energy_kind,
        source.upstream_energy_kind,
        None if state is None else (state.charge, state.multiplicity, state.magnetic_state),
    )
    # Keep legacy digests stable for frames without a declared width.
    if contract := source.qe_smearing_contract:
        return (*base, (contract.kind, contract.degauss_ry))
    return base


def frame_groups(frame: MlpLabeledFrame) -> Iterator[tuple[str, str]]:
    yield "parent", frame.parent_id
    yield "trajectory", frame.trajectory_id
    yield "source", frame.source.source_sha256
    if frame.metal_group is not None:
        yield "metal", frame.metal_group
    if frame.rotation_group is not None:
        yield "rotation", frame.rotation_group
    if frame.source.origin_trajectory_ref is not None:
        yield "origin_trajectory", frame.source.origin_trajectory_ref
