"""Bounded two-fragment geometry sampling. All lengths in Å, all cutoffs supplied per search."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.geometry import minkowski_reduce
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from chem_compute_ml.adsorption import _group, _unit, unwrap


def _nearest(x, y, lattice, reciprocal, *, images_only=False):
    """Enumerate the complete two-dimensional image shell inside a known upper bound."""
    center = x.mean(0) - y.mean(0)
    fractional = center @ reciprocal
    origin = np.rint(fractional)
    if images_only:
        upper = min(np.linalg.norm(lattice, axis=1))
    else:
        upper = float(cdist(x, y + origin @ lattice).min())
    # A winning pair is no farther than upper. The triangle inequality bounds
    # the required shifts relative to the separation of the centroids.
    extent = max(np.linalg.norm(x - x.mean(0), axis=1)) + max(np.linalg.norm(y - y.mean(0), axis=1))
    radius = (upper + extent) * np.linalg.norm(reciprocal, axis=0)
    lower = np.ceil(fractional - radius).astype(int)
    higher = np.floor(fractional + radius).astype(int)
    best = upper
    for i in range(lower[0], higher[0] + 1):
        for j in range(lower[1], higher[1] + 1):
            if images_only and not (i or j):
                continue
            shift = i * lattice[0] + j * lattice[1]
            if np.linalg.norm(center - shift) < best + extent:
                best = min(best, float(cdist(x, y + shift).min()))
    return float(best)


def search_cell(slab, fragments, policy):
    if len(fragments) != 2:
        raise ValueError("periodic_search_requires_two_fragments")
    budget = policy["budget"]
    if type(budget) is not int or not 1 <= budget <= 10000:
        raise ValueError("pose_budget_must_be_1_to_10000")
    limits = policy["minimum_A"]
    if set(limits) != {"surface", "fragment", "image", "vacuum"} or any(
        not 0 <= v < np.inf for v in limits.values()
    ):
        raise ValueError("explicit_nonnegative_minimum_A_required")
    normal = _unit(np.cross(*slab.cell[:2]))
    lattice = minkowski_reduce(slab.cell, pbc=[True, True, False])[0][:2]
    inverse = np.linalg.pinv(lattice)
    axis = _unit(slab.cell[0])
    tangent = _unit(np.cross(normal, axis))
    basis = np.array([axis, tangent])
    height = slab.positions @ normal
    sites = slab.positions[height >= height.max() - policy["site_depth_A"]]
    if not len(sites):
        raise ValueError("empty_surface")
    prepared = []
    for molecule, indices in zip(fragments, policy["axes"], strict=True):
        anchor, tip = _group(indices, len(molecule))
        xyz = unwrap(molecule, list(range(len(molecule))))
        orient = Rotation.align_vectors([normal], [_unit(xyz[tip] - xyz[anchor])])[0]
        prepared.append(orient.apply(xyz - xyz[anchor]))
    tilt = policy["tilt_deg"]
    jitter = policy.get("jitter_A", 0)
    if (
        not 0 <= tilt <= 180
        or not 0 <= jitter < np.inf
        or len(policy["heights_A"]) != 2
        or not np.isfinite(policy["heights_A"]).all()
    ):
        raise ValueError("invalid_rigid_pose_parameters")
    rng = np.random.default_rng(policy["seed"])
    best_score = None
    best = None
    output = None
    first = {k: 0 for k in limits}
    metrics = {k: [] for k in limits}
    accepted = 0
    for trial in range(budget):
        site_ids = [trial % len(sites), int(rng.integers(len(sites)))]
        anchors = sites[site_ids].copy()
        if jitter and trial >= policy.get("jitter_start", 0):
            anchors += rng.uniform(-jitter, jitter, (2, 2)) @ basis
        poses = []
        angles = []
        for xyz, site, h in zip(prepared, anchors, policy["heights_A"], strict=True):
            az = float(rng.uniform(0, 360))
            angle = float(rng.uniform(-tilt, tilt))
            angles.append([az, angle])
            rotation = Rotation.from_rotvec(normal * az, degrees=True) * Rotation.from_rotvec(
                tangent * angle, degrees=True
            )
            poses.append(rotation.apply(xyz) + site + h * normal)
        xyz = np.vstack(poses)
        images = [_nearest(x, x, lattice, inverse, images_only=True) for x in poses]
        distances = {
            "fragment": _nearest(*poses, lattice, inverse),
            "surface": _nearest(xyz, slab.positions, lattice, inverse),
            "image": min(images),
            "vacuum": float(
                abs(slab.cell[2] @ normal)
                - (max(height.max(), max(xyz @ normal)) - min(height.min(), min(xyz @ normal)))
            ),
        }
        for name, value in distances.items():
            metrics[name].append(value)
        failed = next((k for k, d in distances.items() if d < limits[k]), None)
        if failed:
            first[failed] += 1
            continue
        accepted += 1
        score = min(distances["fragment"], distances["image"])
        if best_score is None or score > best_score:
            best_score = score
            best = {
                "trial": trial,
                **distances,
                "self_image_A": images,
                "azimuth_tilt_deg": angles,
                "site_rows": site_ids,
            }
            output = slab.copy()
            for molecule, coords in zip(fragments, poses, strict=True):
                output += Atoms(molecule.symbols, positions=coords)
            output.set_array("momenta", None)
    area = float(np.linalg.norm(np.cross(*slab.cell[:2])))
    return {
        "area_A2": area,
        "coverage_per_A2": 2 / area,
        "surface_site_count": len(sites),
        "attempted": budget,
        "accepted": accepted,
        "sample_budget_exhausted": True,
        "no_sampled_pose_passed": accepted == 0,
        "failure_counts": {k: int(np.sum(np.asarray(v) < limits[k])) for k, v in metrics.items()},
        "first_failure_counts": first,
        "min_median_max_A": {
            k: np.percentile(v, [0, 50, 100]).tolist() for k, v in metrics.items()
        },
        "best": best,
        "selection": "largest minimum fragment and self-image separation among sampled poses",
        "next": "review_geometry"
        if accepted
        else "review_coverage_and_lateral_repeat"
        if first["image"] or first["fragment"]
        else "review_surface_and_vacuum",
        "global_feasibility": "unknown",
    }, output
