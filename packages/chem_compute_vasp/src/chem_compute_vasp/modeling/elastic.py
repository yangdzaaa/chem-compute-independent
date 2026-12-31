from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from chem_compute_vasp.modeling._generated_geometry import (
    _validate_generated_geometry,
    _validate_generation_source,
)
from chem_compute_vasp.modeling.common import (
    LocalModelCandidate,
    ModelingRequestBase,
    dependency_version,
    require_dependency,
)
from chem_compute_vasp.modeling.structures import LocalStructureSnapshot

_Gradients = tuple[tuple[tuple[float, float, float], ...], ...]
_VOIGT_AXES = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


class PairedCartesianDesign(BaseModel):
    """Bound the elastic series to 12 or 24 candidates plus one undeformed host."""

    model_config = ConfigDict(extra="forbid")
    paired_cartesian_amplitudes: tuple[
        Annotated[float, Field(strict=True, gt=0, le=0.02)], ...
    ] = Field(
        min_length=1, max_length=2,
        description="Distinct positive engineering strains. Requires deformation_convention=cartesian.",
    )

    def gradients(self) -> list[list[list[float]]]:
        gradients = []
        for amplitude in self.paired_cartesian_amplitudes:
            for i, j in _VOIGT_AXES:
                for signed in (-amplitude, amplitude):
                    strain = np.zeros((3, 3))
                    strain[i, j] = strain[j, i] = signed if i == j else signed / 2
                    gradients.append((np.eye(3) + strain).tolist())
        # Reject repetitions and amplitudes indistinguishable from zero in F.
        unique = {tuple(np.ravel(f)) for f in gradients}
        if len(unique) != len(gradients) or tuple(np.eye(3).ravel()) in unique:
            raise ValueError("paired amplitudes must produce distinct nonzero strains")
        return gradients


class ElasticStrainRequest(ModelingRequestBase):
    source_structure: LocalStructureSnapshot
    deformation_convention: Literal["lattice_left", "cartesian"] = Field(
        default="lattice_left",
        description="Row lattice A. lattice_left uses F @ A. Cartesian gradients use A @ F.T.",
    )
    strain_matrices: _Gradients = Field(
        min_length=1,
        description="Full gradients F including identity, or paired Cartesian engineering strains.",
    )

    @field_validator(
        "strain_matrices", mode="before",
        json_schema_input_type=Annotated[_Gradients, Field(min_length=1)] | PairedCartesianDesign,
    )
    @classmethod
    def expand_design(cls, value: Any, info: ValidationInfo) -> Any:
        if not isinstance(value, (dict, PairedCartesianDesign)):
            return value
        if info.data.get("deformation_convention") != "cartesian":
            raise ValueError("paired strains require deformation_convention=cartesian")
        return PairedCartesianDesign.model_validate(value).gradients()

    @model_validator(mode="after")
    def validate_strains(self) -> ElasticStrainRequest:
        for matrix in self.strain_matrices:
            _validate_deformation(matrix)
        return self


def paired_strain_design(
    request: ElasticStrainRequest, candidates: tuple[LocalModelCandidate, ...]
) -> list[dict[str, Any]]:
    """Describe actual F-I, not a second copy of the generator's loop order."""
    design = []
    for candidate, gradient in zip(candidates, request.strain_matrices, strict=True):
        strain = np.asarray(gradient) - np.eye(3)
        [(i, j)] = [(i, j) for i, j in _VOIGT_AXES if strain[i, j] != 0]
        design.append({
            "candidate_id": candidate.candidate_id,
            "voigt_component": "xyz"[i] + "xyz"[j],
            "engineering_strain": float(strain[i, j]) * (1 if i == j else 2),
            "strain_tensor": strain.tolist(),
        })
    return design


class ElasticAnalysisRequest(ModelingRequestBase):
    source_structure: LocalStructureSnapshot
    strain_matrices: tuple[tuple[tuple[float, float, float], ...], ...] = Field(min_length=6)
    stress_tensors: tuple[tuple[tuple[float, float, float], ...], ...] = Field(min_length=6)
    stress_unit: Literal["GPa"] = "GPa"
    symmetry_tolerance: float = Field(default=1e-6, gt=0)

    @model_validator(mode="after")
    def validate_strain_stress(self) -> ElasticAnalysisRequest:
        if len(self.strain_matrices) != len(self.stress_tensors):
            raise ValueError("strain_matrices and stress_tensors must have matching lengths")
        strain_voigt: list[tuple[float, ...]] = []
        for strain, stress in zip(self.strain_matrices, self.stress_tensors, strict=True):
            strain_array = _validate_tensor(strain, "strain")
            if not np.allclose(strain_array, strain_array.T, atol=self.symmetry_tolerance, rtol=0):
                raise ValueError("strain tensors must be symmetric")
            stress_array = _validate_tensor(stress, "stress")
            if not np.allclose(stress_array, stress_array.T, atol=self.symmetry_tolerance, rtol=0):
                raise ValueError("stress tensors must be symmetric within symmetry_tolerance")
            strain_voigt.append(_voigt_strain(strain_array))
        if np.linalg.matrix_rank(np.asarray(strain_voigt, dtype=float)) < 6:
            raise ValueError("strain_matrices must span six independent strain directions")
        return self


class ElasticAnalysisResult(ModelingRequestBase):
    source_structure_ref: str = Field(min_length=1)
    strain_count: int = Field(ge=6)
    stress_unit: Literal["GPa"]
    voigt_stiffness_gpa: tuple[tuple[float, ...], ...]
    bulk_modulus_gpa: float
    shear_modulus_gpa: float
    young_modulus_gpa: float
    fit_rmse_gpa: float = Field(ge=0)
    strain_condition_number: float
    minimum_stiffness_eigenvalue_gpa: float
    max_stiffness_asymmetry_gpa: float
    stability_review: str
    input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    algorithm_id: str = "pymatgen.ElasticTensor.from_pseudoinverse"
    algorithm_version: str = Field(min_length=1)
    warnings: tuple[str, ...] = (
        "elastic_result_requires_strain_volume_convergence_and_independent_review",
        "elastic_moduli_are_not_a_born_stability_or_claim_release_decision",
    )
    qualification_ceiling: str = "engineering_validation"


def analyze_elastic_stress_strain(
    request: ElasticAnalysisRequest,
) -> ElasticAnalysisResult:
    """Fit an elastic tensor from supplied stress data without executing VASP."""
    request.validate_decisions()
    require_dependency("pymatgen")
    from pymatgen.core.elasticity.elastic import ElasticTensor

    strains = np.asarray(request.strain_matrices, dtype=float)
    stresses = np.asarray(request.stress_tensors, dtype=float)
    try:
        tensor: Any = ElasticTensor.from_pseudoinverse(strains, stresses)
        predicted = np.asarray([tensor.calculate_stress(strain) for strain in strains])
        fit_rmse = float(np.sqrt(np.mean(np.square(predicted - stresses))))
        voigt = np.asarray(tensor.voigt, dtype=float)
        bulk = float(tensor.k_voigt)
        shear = float(tensor.g_voigt)
        young = float(tensor.y_mod) / 1_000_000_000.0
    except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
        raise ValueError(
            "pymatgen elastic tensor fitting failed for the supplied stress set"
        ) from exc
    payload = request.model_dump(mode="json", exclude={"decision_context"})
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    design = np.array([_voigt_strain(x) for x in strains])
    design[:, 3:] *= 2
    asymmetry = float(np.max(np.abs(voigt-voigt.T)))
    minimum = float(np.linalg.eigvalsh((voigt+voigt.T)/2).min())
    return ElasticAnalysisResult(
        request_id=request.request_id,
        decision_context=request.decision_context,
        source_structure_ref=request.source_structure.structure_id,
        strain_count=len(strains),
        stress_unit=request.stress_unit,
        voigt_stiffness_gpa=tuple(tuple(float(value) for value in row) for row in voigt),
        bulk_modulus_gpa=bulk,
        shear_modulus_gpa=shear,
        young_modulus_gpa=young,
        fit_rmse_gpa=fit_rmse,
        strain_condition_number=float(np.linalg.cond(design)),
        minimum_stiffness_eigenvalue_gpa=minimum,
        max_stiffness_asymmetry_gpa=asymmetry,
        stability_review=("asymmetric" if asymmetry > request.symmetry_tolerance
                          else "positive_definite" if minimum > 0 else "non_positive_stiffness"),
        input_sha256=hashlib.sha256(encoded).hexdigest(),
        algorithm_version=dependency_version("pymatgen"),
    )


def build_elastic_strain_candidates(
    request: ElasticStrainRequest,
) -> tuple[LocalModelCandidate, ...]:
    """Deform a row lattice at fixed fractional coordinates.

    Preserve the legacy lattice operation by default. For Cartesian gradients
    follow pymatgen Deformation.apply_to_structure, i.e. x' = F x.
    """
    request.validate_decisions()
    source = request.source_structure
    _validate_generation_source(source, label="elastic strain source")
    if not request.strain_matrices:
        raise ValueError("elastic strain generation requires at least one deformation")
    # Check again at the operation boundary: model_copy/model_construct can
    # otherwise carry a matrix that bypassed the request's model validator.
    deformations = tuple(_validate_deformation(matrix) for matrix in request.strain_matrices)
    base = np.asarray(source.lattice_angstrom, dtype=float)
    if request.deformation_convention not in {"cartesian", "lattice_left"}:
        raise ValueError("unsupported elastic deformation convention")
    cartesian = request.deformation_convention == "cartesian"
    snapshots: list[LocalStructureSnapshot] = []
    for index, deformation in enumerate(deformations):
        # Derive the prescribed cell independently of the vectorized generator,
        # so a transpose or multiplication-order mistake cannot validate itself.
        prescribed_cell = [
            [
                sum(float(deformation[axis, k]) * float(base[row, k]) for k in range(3))
                if cartesian
                else sum(float(deformation[row, k]) * float(base[k, axis]) for k in range(3))
                for axis in range(3)
            ]
            for row in range(3)
        ]
        with np.errstate(over="ignore", invalid="ignore"):
            lattice = (base @ deformation.T if cartesian else deformation @ base).tolist()
        snapshot = LocalStructureSnapshot.from_payload(
            structure_id=f"{request.request_id}.strain-{index:04d}",
            species=source.species,
            lattice_angstrom=lattice,
            fractional_coordinates=source.fractional_coordinates,
            pbc=source.pbc,
            atom_identity=source.atom_identity,
        )
        _validate_generated_geometry(
            snapshot,
            reference_species=source.species,
            reference_cell=prescribed_cell,
            reference_fractional=source.fractional_coordinates,
            expected_displacements_angstrom=np.zeros((len(source.species), 3)),
            expected_pbc=source.pbc,
            label=f"elastic strain image {index}",
        )
        snapshots.append(snapshot)
    candidates: list[LocalModelCandidate] = []
    for index, snapshot in enumerate(snapshots):
        candidates.append(
            LocalModelCandidate.issue(
                candidate_id=f"{snapshot.structure_id}.candidate",
                operation="elastic_strain_generation",
                source_structure_ref=request.source_structure.structure_id,
                structure=snapshot,
                decision_context=request.decision_context,
                algorithm_id="numpy.linalg.elastic_deformation",
                algorithm_version=dependency_version("numpy"),
                input_payload=request.model_dump(mode="json", exclude={"decision_context"}),
                warnings=("elastic_tensor_requires_authorized_stress_calculations_and_strain_fit",),
                metadata={
                    "strain_index": index, "strain_matrix": deformations[index].tolist(),
                    "deformation_convention": request.deformation_convention,
                    "row_lattice_transform": "A @ F.T" if cartesian else "F @ A",
                },
            )
        )
    return tuple(candidates)


def _validate_deformation(matrix: tuple[tuple[float, float, float], ...]) -> np.ndarray:
    deformation = _validate_tensor(matrix, "strain_matrices")
    with np.errstate(over="ignore", invalid="ignore"):
        determinant = np.linalg.det(deformation)
    if not np.isfinite(determinant) or determinant <= 0:
        raise ValueError("deformation matrix must have a finite positive determinant")
    return deformation


def _validate_tensor(
    tensor: tuple[tuple[float, float, float], ...],
    label: str,
) -> np.ndarray:
    if len(tensor) != 3 or any(len(row) != 3 for row in tensor):
        raise ValueError(f"{label} tensors must be 3x3")
    array = np.asarray(tensor, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} tensors must contain finite values")
    return array


def _voigt_strain(tensor: np.ndarray) -> tuple[float, ...]:
    return (
        float(tensor[0, 0]),
        float(tensor[1, 1]),
        float(tensor[2, 2]),
        float(tensor[1, 2]),
        float(tensor[0, 2]),
        float(tensor[0, 1]),
    )
