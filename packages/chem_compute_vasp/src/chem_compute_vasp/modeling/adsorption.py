from __future__ import annotations

import math
from itertools import combinations, islice
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from chem_compute_vasp.modeling._generated_geometry import _surface_image_shifts
from chem_compute_vasp.modeling.adapters import (
    pymatgen_supercell,
    snapshot_from_pymatgen,
    snapshot_from_pymatgen_supercell,
    snapshot_to_pymatgen,
)
from chem_compute_vasp.modeling.common import (
    LocalModelCandidate,
    ModelingRequestBase,
    dependency_version,
)
from chem_compute_vasp.modeling.structures import AtomIdentity, LocalStructureSnapshot


class AdsorbateCollisionError(ValueError):
    """A proposed adsorbate touches another object or its own periodic image."""

    def __init__(self, kind: str, distance: float, minimum: float) -> None:
        self.kind = kind
        super().__init__(
            f"adsorbate placement violates the periodic minimum interatomic distance "
            f"({kind}: {distance:.6g} < {minimum:.6g} angstrom)"
        )


class AdsorbateModelingRequest(ModelingRequestBase):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slab: LocalStructureSnapshot
    adsorbate: LocalStructureSnapshot
    distance_angstrom: float = Field(gt=0)
    symm_reduce: float = Field(default=0.01, ge=0)
    site_kinds: tuple[Literal["all", "ontop", "bridge", "hollow", "fcc", "hcp", "subsurface"], ...] = ("all",)
    azimuth_angles_deg: tuple[float, ...] = (0.0,)
    orientation_anchor_index: int | None = Field(default=None, ge=0)
    surface_supercell: tuple[int, int, int] = (1, 1, 1)
    coverage_fractions: tuple[float, ...] = Field(
        default=(1.0,), description="Fractions of enumerated sites. Each must select a whole number of sites."
    )
    max_configurations: int = Field(default=128, ge=1, le=10000)
    retain_equivalent_seeds: bool = False
    min_interatomic_distance_angstrom: float = Field(default=0.7, gt=0, le=3)

    @field_validator("coverage_fractions")
    @classmethod
    def validate_coverage(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value or any(not 0 <= item <= 1 for item in value):
            raise ValueError("coverage_fractions must be between 0 and 1")
        if len(value) != len({round(item, 6) for item in value}):
            raise ValueError("coverage fractions must have unique six-decimal identifiers")
        return value

    @field_validator("surface_supercell")
    @classmethod
    def validate_surface_supercell(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(item < 1 for item in value) or value[2] != 1:
            raise ValueError("surface_supercell must be positive with one slab along c")
        return value

    @field_validator("azimuth_angles_deg")
    @classmethod
    def validate_azimuth_angles(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value or len(value) > 72 or any(not math.isfinite(angle) for angle in value):
            raise ValueError("azimuth_angles_deg must contain 1 to 72 finite angles")
        normalized = tuple(round(float(angle) % 360.0, 8) for angle in value)
        if len(normalized) != len({round(angle, 3) % 360 for angle in normalized}):
            raise ValueError("azimuth_angles_deg must not contain duplicate orientations")
        return normalized

    @field_validator("orientation_anchor_index")
    @classmethod
    def validate_orientation_anchor(cls, value: int | None, info: Any) -> int | None:
        adsorbate = info.data.get("adsorbate")
        if value is not None and adsorbate is not None and value >= len(adsorbate.species):
            raise ValueError("orientation_anchor_index is outside the adsorbate atom range")
        return value


class AdsorptionSite(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    site_id: str
    kind: str
    fractional_coordinates: tuple[float, float, float]


class AdsorptionEnumeration(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sites: tuple[AdsorptionSite, ...]
    coverage_fraction: float = Field(ge=0, le=1)
    lattice_angstrom: tuple[tuple[float, float, float], ...]


def _surface_cell(request: AdsorbateModelingRequest) -> Any:
    if not all(request.slab.pbc[:2]):
        raise ValueError("adsorption site enumeration requires in-plane periodicity")
    slab = (
        snapshot_to_pymatgen(request.slab) if request.surface_supercell == (1, 1, 1)
        else pymatgen_supercell(request.slab, request.surface_supercell)
    )
    if request.slab.pbc[2]:
        shifts = _surface_image_shifts(slab.lattice.matrix, slab.cart_coords)
        for shift in set(shifts) - {0}:
            slab.translate_sites(
                np.flatnonzero(shifts == shift).tolist(), [0, 0, int(shift)], to_unit_cell=False
            )
    return slab


def _substrate(request: AdsorbateModelingRequest, slab: Any) -> LocalStructureSnapshot:
    if request.surface_supercell == (1, 1, 1):
        return _as_substrate_snapshot(
            request.slab.model_copy(update={"fractional_coordinates": slab.frac_coords.tolist()})
        )
    return _as_substrate_snapshot(
        snapshot_from_pymatgen_supercell(
            slab,
            source_snapshot=request.slab,
            scaling_matrix=request.surface_supercell,
            structure_id=f"{request.request_id}.surface",
        )
    )


def enumerate_adsorption_sites(request: AdsorbateModelingRequest) -> AdsorptionEnumeration:
    request.validate_decisions()
    return _sites_for_cell(request, _surface_cell(request))


def _sites_for_cell(request: AdsorbateModelingRequest, slab: Any) -> AdsorptionEnumeration:
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder

    finder: Any = AdsorbateSiteFinder(slab)
    kinds = ("ontop", "bridge", "hollow") if "all" in request.site_kinds else request.site_kinds
    positions = tuple(dict.fromkeys("hollow" if kind in {"fcc", "hcp"} else kind for kind in kinds))
    raw = finder.find_adsorption_sites(
        distance=request.distance_angstrom,
        symm_reduce=request.symm_reduce,
        positions=positions,
        put_inside=request.slab.pbc[2],
    )
    if not request.slab.pbc[2]:
        # Pymatgen's put_inside wraps all three axes before adding the height.
        # Reproduce that order only along a,b: c may include a lateral offset.
        lattice = finder.slab.lattice
        lift = request.distance_angstrom * np.asarray(finder.mvec)
        for position in positions:
            for index, site in enumerate(raw.get(position, [])):
                base = lattice.get_fractional_coords(site - lift)
                shift = np.floor(base[:2]) @ lattice.matrix[:2]
                raw[position][index] = site - shift
    sites = []
    classify_hollows = any(kind in {"fcc", "hcp"} for kind in kinds)
    hollow_types = (
        _classify_hollow_sites(
            finder,
            raw.get("hollow", []),
            distance_angstrom=request.distance_angstrom,
        )
        if classify_hollows
        else {}
    )
    seen: set[tuple[str, tuple[float, float, float]]] = set()
    for kind in kinds:
        kind_sites = (
            hollow_types.get(kind, []) if kind in {"fcc", "hcp"} else raw.get(kind, [])
        )
        for index, coordinate in enumerate(kind_sites):
            coords = finder.slab.lattice.get_fractional_coords(coordinate)
            fractional = (
                round(float(coords[0]), 8),
                round(float(coords[1]), 8),
                round(float(coords[2]), 8),
            )
            key = (kind, fractional)
            if key in seen:
                continue
            seen.add(key)
            sites.append(
                AdsorptionSite(
                    site_id=f"{kind}-{index}",
                    kind=kind,
                    fractional_coordinates=fractional,
                )
            )
    return AdsorptionEnumeration(
        sites=tuple(sites), coverage_fraction=0.0, lattice_angstrom=slab.lattice.matrix.tolist()
    )


def _classify_hollow_sites(
    finder: Any,
    hollow_coordinates: list[Any],
    *,
    distance_angstrom: float,
) -> dict[str, list[Any]]:
    """Classify triangular hollows from the next substrate layer's registry."""
    surface_sites = list(finder.surface_sites)
    subsurface_sites = list(finder.subsurface_sites())
    if not hollow_coordinates or not surface_sites or not subsurface_sites:
        raise ValueError("fcc_hcp_classification_requires_hollow_and_subsurface_sites")
    normal = np.asarray(finder.mvec, dtype=float)
    normal /= np.linalg.norm(normal)
    top_height = max(float(np.dot(site.coords, normal)) for site in surface_sites)
    subsurface_heights = [float(np.dot(site.coords, normal)) for site in subsurface_sites]
    nearest_subsurface_height = max(subsurface_heights)
    layer_spacing = top_height - nearest_subsurface_height
    if layer_spacing <= 0.25:
        raise ValueError("fcc_hcp_classification_requires_distinct_surface_layers")
    from ase.geometry import find_mic

    lattice = np.array(finder.slab.lattice.matrix, dtype=float)
    lattice[2] = normal
    coordinates = np.asarray([site.coords for site in subsurface_sites])
    depths = top_height - coordinates @ normal
    groups: dict[str, list[Any]] = {"fcc": [], "hcp": []}
    for coordinate in hollow_coordinates:
        projected = np.asarray(coordinate, dtype=float) - distance_angstrom * normal
        delta = coordinates - projected
        lateral = delta - (delta @ normal)[:, None] * normal
        _, lengths = find_mic(lateral, lattice, pbc=[True, True, False])
        registered = depths[(depths > 0.25) & (lengths <= 0.45)]
        if not len(registered):
            raise ValueError("fcc_hcp_classification_requires_registered_111_hollow_geometry")
        depth = float(registered.min())
        kind = "hcp" if depth <= 1.5 * layer_spacing else "fcc"
        groups[kind].append(coordinate)
    return groups


def _rotate_adsorbate(adsorbate: Any, *, angle_deg: float, anchor_index: int | None) -> Any:
    from pymatgen.core.structure import Molecule

    coordinates = np.asarray(adsorbate.cart_coords, dtype=float).copy()
    if anchor_index is None:
        minimum_z = float(coordinates[:, 2].min())
        anchor = coordinates[np.abs(coordinates[:, 2] - minimum_z) <= 1e-8].mean(axis=0)
    else:
        anchor = coordinates[anchor_index].copy()
    coordinates -= anchor
    angle = math.radians(angle_deg)
    rotation = np.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    coordinates = coordinates @ rotation.T
    return Molecule([str(site.specie) for site in adsorbate.sites], coordinates)


def place_adsorbate_candidate(
    request: AdsorbateModelingRequest,
    site: AdsorptionSite,
    *,
    coverage_fraction: float = 1.0,
) -> LocalModelCandidate:
    request.validate_decisions()
    if not 0 <= coverage_fraction <= 1:
        raise ValueError("coverage_fraction must be between 0 and 1")
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder

    slab = _surface_cell(request)
    from pymatgen.core.structure import Molecule

    adsorbate_structure = snapshot_to_pymatgen(request.adsorbate)
    adsorbate = Molecule(
        [str(site.specie) for site in adsorbate_structure.sites],
        adsorbate_structure.cart_coords,
    )
    finder = AdsorbateSiteFinder(slab)
    coordinate = slab.lattice.get_cartesian_coords(site.fractional_coordinates)
    placed = finder.add_adsorbate(
        _rotate_adsorbate(adsorbate, angle_deg=request.azimuth_angles_deg[0],
                          anchor_index=request.orientation_anchor_index),
        coordinate, translate=request.orientation_anchor_index is None,
    )
    _validate_adsorbate_collisions(
        placed,
        base_atom_count=len(slab),
        minimum_distance=request.min_interatomic_distance_angstrom,
    )
    snapshot = _snapshot_after_adsorbate_addition(
        placed,
        base_snapshot=_substrate(request, slab),
        adsorbate_snapshot=request.adsorbate,
        structure_id=f"{request.request_id}.{site.site_id}",
    )
    return LocalModelCandidate.issue(
        candidate_id=f"{request.request_id}.{site.site_id}.candidate",
        operation="adsorbate_placement",
        source_structure_ref=request.slab.structure_id,
        structure=snapshot,
        decision_context=request.decision_context,
        algorithm_id="pymatgen.AdsorbateSiteFinder.add_adsorbate",
        algorithm_version=dependency_version("pymatgen"),
        input_payload={
            **request.model_dump(mode="json", exclude={"decision_context"}),
            "site": site.model_dump(mode="json"),
            "coverage_fraction": coverage_fraction,
        },
        warnings=("adsorbate_orientation_and_relaxation_review_required",),
        metadata={
            "coverage_fraction": coverage_fraction,
            "coverage_site_count": 1,
            "surface_area_angstrom2": _surface_area_angstrom2(slab),
            "adsorbates_per_nm2": 100.0 / _surface_area_angstrom2(slab),
            "minimum_interatomic_distance_angstrom": request.min_interatomic_distance_angstrom,
        },
    )


def _surface_representatives(
    seeds: list[LocalModelCandidate], slab: LocalStructureSnapshot, molecule_size: int,
) -> dict[str, list[int]]:
    """Compare whole placed molecules under symmetries of the constrained bare slab."""
    if len(seeds) < 2:
        return {s.candidate_id: [s.metadata["site_combination_index"]] for s in seeds}
    import spglib
    from scipy.spatial import cKDTree

    tol = 1e-5  # Cartesian angstrom, independent of vacuum and slab atom count.
    cell = np.asarray(slab.lattice_angstrom)
    labels: dict[tuple[str, str], int] = {}
    types = [labels.setdefault((a.element, a.constraint_identity), len(labels) + 1)
             for a in slab.atom_identity]
    symmetry = spglib.get_symmetry((cell, slab.fractional_coordinates, types), symprec=tol)
    if not symmetry:
        return {s.candidate_id: [s.metadata["site_combination_index"]] for s in seeds}
    rotations, shifts = symmetry["rotations"], symmetry["translations"].copy()
    # Preserve the signed height above the same face. Only a,b images may differ.
    shifts[:, 2] -= np.rint(shifts[:, 2])
    keep = (rotations[:, 2, :] == [0, 0, 1]).all(axis=1) & (np.abs(shifts[:, 2]) < 1e-12)
    rotations, shifts = rotations[keep], shifts[keep]
    representatives = []
    members: dict[str, list[int]] = {}
    for seed in seeds:
        snapshot = seed.structure
        index = seed.metadata["site_combination_index"]
        poses = np.asarray(snapshot.fractional_coordinates[len(types):]).reshape(-1, molecule_size, 3)
        # Allow permutations of identical copies, not row swaps within a molecule.
        # The fractional nearest anchor proposes a map only; verify every atom in Å.
        transformed = poses @ rotations[:, None].swapaxes(-1, -2) + shifts[:, None, None]
        for representative_id, reference, anchors in representatives:
            indices = anchors.query(transformed[:, :, 0] % 1)[1]
            bijective = (np.sort(indices, axis=1) == np.arange(len(poses))).all(axis=1)
            if not bijective.any():
                continue
            delta = transformed[bijective] - reference[indices[bijective]]
            delta[..., :2] -= np.rint(delta[:, :, :1, :2])
            if (np.linalg.norm(delta @ cell, axis=-1) <= tol).all(axis=(1, 2)).any():
                members[representative_id].append(index)
                break
        else:
            members[seed.candidate_id] = [index]
            # Modulo of a tiny negative coordinate can round up to exactly 1.
            wrapped = poses[:, 0] % 1
            wrapped[wrapped == 1] = 0
            representatives.append((seed.candidate_id, poses, cKDTree(wrapped, boxsize=1)))
    return members


def enumerate_adsorbate_candidates(
    request: AdsorbateModelingRequest,
) -> tuple[LocalModelCandidate, ...]:
    """Enumerate bounded site combinations after applying a surface supercell."""
    request.validate_decisions()
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    from pymatgen.core.structure import Molecule

    slab = _surface_cell(request)
    supercell_slab = _substrate(request, slab)
    sites = _sites_for_cell(request, slab).sites
    if not sites and any(request.coverage_fractions):
        raise ValueError("positive coverage requires at least one matching adsorption site")
    targets = []
    for fraction in request.coverage_fractions:
        count = fraction * len(sites)
        if not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-8):
            raise ValueError(
                f"coverage {fraction} cannot occupy a whole number of {len(sites)} sites; "
                "change coverage, expand the surface cell or disable symmetry reduction"
            )
        targets.append(round(count))
    angles_per_target = [len(request.azimuth_angles_deg) if count else 1 for count in targets]
    if sum(angles_per_target) > request.max_configurations:
        raise ValueError("max_configurations must allow each requested coverage and azimuth")
    adsorbate_structure = snapshot_to_pymatgen(request.adsorbate)
    adsorbate = Molecule(
        [str(site.specie) for site in adsorbate_structure.sites],
        adsorbate_structure.cart_coords,
    )
    rotations = {
        angle: _rotate_adsorbate(
            adsorbate, angle_deg=angle, anchor_index=request.orientation_anchor_index
        )
        for angle in request.azimuth_angles_deg
    }
    # A molecule along the rotation axis can visit several azimuths without
    # visiting a new pose. Preserve requested seeds for independent fitting.
    first_angle: dict[float, float] = {}
    for angle, molecule in rotations.items():
        first_angle[angle] = next(
            (
                other
                for other, representative in first_angle.items()
                if other == representative
                and np.allclose(
                    molecule.cart_coords, rotations[other].cart_coords, atol=1e-8, rtol=0
                )
            ),
            angle,
        )
    candidates: list[LocalModelCandidate] = []
    possible = visited = 0
    collisions: dict[str, int] = {}
    last_collision: AdsorbateCollisionError | None = None
    remaining_minimum = sum(angles_per_target)
    for coverage_fraction, target, angle_count in zip(
        request.coverage_fractions, targets, angles_per_target, strict=True
    ):
        remaining_minimum -= angle_count
        possible += math.comb(len(sites), target) * (len(request.azimuth_angles_deg) if target else 1)
        configurations = (
            iter(((),))
            if target == 0
            else islice(
                combinations(range(len(sites)), target),
                (request.max_configurations - visited - remaining_minimum) // angle_count,
            )
        )
        for configuration_index, selected_indices in enumerate(configurations):
            angles = request.azimuth_angles_deg if target else request.azimuth_angles_deg[:1]
            selected_sites = [sites[index] for index in selected_indices]
            for angle in angles:
                visited += 1
                rejected = False
                current = slab.copy()
                current_snapshot = supercell_slab
                rotated_adsorbate = rotations[angle]
                for site in selected_sites:
                    finder = AdsorbateSiteFinder(current)
                    base_atom_count = len(current)
                    current = finder.add_adsorbate(
                        rotated_adsorbate,
                        current.lattice.get_cartesian_coords(site.fractional_coordinates),
                        translate=request.orientation_anchor_index is None,
                    )
                    try:
                        _validate_adsorbate_collisions(
                            current,
                            base_atom_count=base_atom_count,
                            minimum_distance=request.min_interatomic_distance_angstrom,
                        )
                    except AdsorbateCollisionError as exc:
                        collisions[exc.kind] = collisions.get(exc.kind, 0) + 1
                        last_collision = exc
                        rejected = True
                        break
                    current_snapshot = _snapshot_after_adsorbate_addition(
                        current,
                        base_snapshot=current_snapshot,
                        adsorbate_snapshot=request.adsorbate,
                        structure_id=(
                            f"{request.request_id}.coverage-{coverage_fraction:.6f}.config-"
                            f"{configuration_index:04d}.site-{site.site_id}.az-{angle:08.3f}"
                        ),
                    )
                if rejected:
                    continue
                snapshot = LocalStructureSnapshot.from_payload(
                    structure_id=(
                        f"{request.request_id}.coverage-{coverage_fraction:.6f}.config-"
                        f"{configuration_index:04d}.az-{angle:08.3f}"
                    ),
                    species=current_snapshot.species,
                    lattice_angstrom=current_snapshot.lattice_angstrom,
                    fractional_coordinates=current_snapshot.fractional_coordinates,
                    pbc=current_snapshot.pbc,
                    constraints=current_snapshot.constraints,
                    atom_identity=current_snapshot.atom_identity,
                )
                candidates.append(
                    LocalModelCandidate.issue(
                        candidate_id=f"{snapshot.structure_id}.candidate",
                        operation="adsorbate_coverage_enumeration",
                        source_structure_ref=request.slab.structure_id,
                        structure=snapshot,
                        decision_context=request.decision_context,
                        algorithm_id="pymatgen.AdsorbateSiteFinder+surface_symmetry",
                        algorithm_version=dependency_version("pymatgen"),
                        input_payload={
                            **request.model_dump(mode="json", exclude={"decision_context"}),
                            "coverage_fraction": coverage_fraction,
                            "site_ids": [site.site_id for site in selected_sites],
                            "azimuth_angle_deg": angle,
                            "orientation_anchor_index": request.orientation_anchor_index,
                        },
                        warnings=(
                            "coverage_is_bounded_site_count_and_requires_surface_area_normalization",
                            "adsorbate_orientation_and_relaxation_review_required",
                        ),
                        metadata={
                            "coverage_fraction": coverage_fraction,
                            "site_combination_index": configuration_index,
                            "first_matching_azimuth_deg": first_angle[angle] if target else None,
                            "coverage_site_count": target,
                            "surface_area_angstrom2": _surface_area_angstrom2(slab),
                            "adsorbates_per_nm2": (target * 100.0 / _surface_area_angstrom2(slab)),
                            "site_ids": [site.site_id for site in selected_sites],
                            "azimuth_angle_deg": angle,
                            "orientation_anchor_index": request.orientation_anchor_index,
                            "surface_supercell": list(request.surface_supercell),
                            "minimum_interatomic_distance_angstrom": (
                                request.min_interatomic_distance_angstrom
                            ),
                        },
                    )
                )
    if not candidates and last_collision is not None:
        raise last_collision
    members: dict[str, list[int]] = {}
    if not request.retain_equivalent_seeds:
        # A full-cell StructureMatcher fit can absorb a change of registry
        # of a small adsorbate on a large slab. Compare like seed classes
        # only, preserving multiplicities and the requested angle. A generic
        # hollow and its classified counterpart share the same finder point.
        classified = {
            site.fractional_coordinates: site.kind
            for site in sites if site.kind in {"fcc", "hcp"}
        }
        kinds = {
            site.site_id: classified.get(site.fractional_coordinates, site.kind)
            if site.kind == "hollow" else site.kind
            for site in sites
        }
        groups: dict[tuple[float, float, tuple[str, ...]], list[LocalModelCandidate]] = {}
        for candidate in candidates:
            registry = tuple(sorted(kinds[key] for key in candidate.metadata["site_ids"]))
            group = (candidate.metadata["coverage_fraction"], candidate.metadata["azimuth_angle_deg"], registry)
            groups.setdefault(group, []).append(candidate)
        for seeds in groups.values():
            members.update(_surface_representatives(seeds, supercell_slab, len(request.adsorbate.species)))
    retained = [candidate for candidate in candidates if request.retain_equivalent_seeds
                or candidate.candidate_id in members]
    repeated = sum(
        row.metadata["coverage_site_count"] > 0
        and row.metadata["first_matching_azimuth_deg"] != row.metadata["azimuth_angle_deg"]
        for row in candidates
    )
    accounting = {
        "site_count_after_symmetry": len(sites),
        "possible_site_orientations": possible,
        "visited": visited,
        "unsampled": possible - visited,
        "budget_limited": possible > visited,
        "collision_rejections": collisions,
        "repeated_directions_at_same_sites": repeated,
        "ordered_direction_atol_A": 1e-8,
        "equivalent_seeds_omitted": len(candidates) - len(retained),
        "post_fit_equivalence": "not_evaluated",
    }
    return tuple(
        candidate.model_copy(update={"metadata": {
            **candidate.metadata, "enumeration": accounting,
            # Only visited, collision-free seeds at this coverage and angle.
            # Not an orbit size for a truncated search or a statistical weight.
            **({"equivalent_site_combination_indices": members[candidate.candidate_id]}
               if not request.retain_equivalent_seeds else {}),
        }})
        for candidate in retained
    )


def _validate_adsorbate_collisions(
    placed: Any,
    *,
    base_atom_count: int,
    minimum_distance: float,
) -> None:
    fractional = placed.frac_coords
    distances = placed.lattice.get_all_distances(
        fractional[:base_atom_count], fractional[base_atom_count:]
    )
    if distances.size and float(distances.min()) < minimum_distance:
        raise AdsorbateCollisionError("substrate_or_other_adsorbate", float(distances.min()), minimum_distance)
    # Placement keeps the molecule unwrapped. Image zero contains its own
    # bonds; only nonzero lattice translations belong to other copies.
    _, points, offsets, separations = placed.get_neighbor_list(
        minimum_distance, sites=placed.sites[base_atom_count:], exclude_self=False,
    )
    cross_image = (points >= base_atom_count) & np.any(offsets != 0, axis=1)
    if np.any(cross_image):
        closest = float(separations[cross_image].min())
        if closest < minimum_distance:
            raise AdsorbateCollisionError("periodic_self_image", closest, minimum_distance)


def _surface_area_angstrom2(structure: Any) -> float:
    lattice = structure.lattice.matrix
    area = float(np.linalg.norm(np.cross(lattice[0], lattice[1])))
    if area <= 0:
        raise ValueError("surface lattice vectors must define a positive area")
    return area


def _as_substrate_snapshot(snapshot: LocalStructureSnapshot) -> LocalStructureSnapshot:
    identities = tuple(
        item.model_copy(update={"role": "substrate"})
        if item.role == "unspecified"
        else item
        for item in snapshot.atom_identity
    )
    return LocalStructureSnapshot.from_payload(
        structure_id=snapshot.structure_id,
        species=snapshot.species,
        lattice_angstrom=snapshot.lattice_angstrom,
        fractional_coordinates=snapshot.fractional_coordinates,
        pbc=snapshot.pbc,
        constraints=snapshot.constraints,
        atom_identity=tuple(identities),
    )


def _snapshot_after_adsorbate_addition(
    structure: Any,
    *,
    base_snapshot: LocalStructureSnapshot,
    adsorbate_snapshot: LocalStructureSnapshot,
    structure_id: str,
) -> LocalStructureSnapshot:
    if adsorbate_snapshot.constraints:
        raise ValueError("constrained adsorbate requires explicit remapping after placement")
    converted = snapshot_from_pymatgen(structure, structure_id=structure_id)
    base_count = len(base_snapshot.species)
    adsorbate_count = len(adsorbate_snapshot.species)
    if converted.species[:base_count] != base_snapshot.species:
        raise ValueError("adsorbate placement changed substrate atom order")
    added_species = converted.species[base_count:]
    if len(added_species) % adsorbate_count:
        raise ValueError("adsorbate placement returned an incomplete adsorbate identity mapping")
    repeats = len(added_species) // adsorbate_count
    if added_species != adsorbate_snapshot.species * repeats:
        raise ValueError("adsorbate placement changed adsorbate atom order")
    identities = [
        item.model_copy(update={"role": "substrate"})
        if item.role == "unspecified"
        else item
        for item in base_snapshot.atom_identity
    ]
    next_source_index = max((item.source_index for item in identities), default=-1) + 1
    for _ in range(repeats):
        for item in adsorbate_snapshot.atom_identity:
            identities.append(
                AtomIdentity(
                    source_index=next_source_index,
                    parent_source_index=(
                        item.parent_source_index
                        if item.parent_source_index is not None
                        else item.source_index
                    ),
                    element=item.element,
                    role="adsorbate" if item.role == "unspecified" else item.role,
                    constraint_identity="free",
                )
            )
            next_source_index += 1
    return LocalStructureSnapshot.from_payload(
        structure_id=structure_id,
        species=converted.species,
        lattice_angstrom=converted.lattice_angstrom,
        fractional_coordinates=converted.fractional_coordinates,
        pbc=base_snapshot.pbc,
        constraints=base_snapshot.constraints,
        atom_identity=tuple(identities),
    )
