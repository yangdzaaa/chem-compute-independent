"""Electronic adsorption energies from three local VASP runs per observation."""

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from chem_compute_core.runtime_support import JsonDict

from chem_compute_vasp.electronic_compatibility import method_evidence


def dos_energy_alignment(run, frame, total_ev):
    """Compare the DOS calculation with the step used by Vasprun.final_energy."""
    from copy import copy

    from chem_compute_vasp.electronic_sources import ordered_geometry_check

    n = len(run.ionic_steps)
    index = frame.get("calculation_1based")
    result = dict(dos_calculation_1based=index, energy_calculation_1based=n, final_total_ev=total_ev)
    if not index or index > n or "fractional" not in frame:
        return {**result, "status": "unknown", "reason": "dos_energy_frame_unavailable"}
    if index != n:
        # Use the same VASP e_0 correction as for the final energy. Never
        # substitute the earlier energy for the final adsorption-energy term.
        prefix = copy(run)
        prefix.ionic_steps = run.ionic_steps[:index]
        energy = prefix.final_energy
        result["dos_total_ev"] = float(energy) if math.isfinite(energy) else None
        last = run.ionic_steps[-1].get("structure")
        result["geometry"] = ordered_geometry_check(last, frame) if last is not None else {"status": "unknown"}
        return {**result, "status": "different_calculations", "reason": "dos_not_final_calculation"}
    result["dos_total_ev"] = total_ev
    # The study also uses finalpos for its geometry fingerprint.
    result["geometry"] = ordered_geometry_check(run.final_structure, frame)
    if result["geometry"]["status"] != "matched":
        return {**result, "status": "conflict", "reason": "dos_finalpos_mismatch"}
    return {**result, "status": "matched"}


def energy_fields(run):
    def finite(value):
        return float(value) if value is not None and math.isfinite(value) else None

    return dict(
        total_ev=finite(run.final_energy),
        electrons=finite(run.parameters.get("NELECT")),
        corrections={
            k: run.parameters.get(k, run.incar.get(k))
            for k in ("LDIPOL", "IDIPOL", "LSOL", "EB_K", "EFIELD")
        },
    )


@lru_cache(maxsize=128)
def reference_data(verified, digest):
    from chem_compute_vasp.electronic_bands import read_band_run
    from chem_compute_vasp.electronic_descriptors import unchanged

    run = read_band_run(verified[0], parse_eigen=False)
    unchanged([verified])
    return dict(
        **energy_fields(run),
        **method_evidence(run),
        symbols=run.atomic_symbols,
        fractional=run.final_structure.frac_coords.tolist(),
        lattice_angstrom=run.final_structure.lattice.matrix.tolist(),
        electronic_converged=bool(run.converged_electronic),
        ionic_converged=bool(run.converged_ionic),
    )


def reference(root, spec, cache, incremental):
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file

    key = (spec["path"], spec["source_sha256"].lower())
    if key not in cache:
        verified = verified_file(root, spec, 512_000_000, incremental=incremental)
        if verified[0].suffix.lower() != ".xml":
            raise ValueError("reference_xml_required")
        cache[key] = verified, reference_data(verified, key[1])
    stamp, record = cache[key]
    unchanged([stamp])
    return record


def difference(ads, clean, gas, meta):
    import numpy as np

    if Counter(ads["symbols"]) != Counter(clean["symbols"]) + Counter(meta["species"]):
        raise ValueError("clean_composition_mismatch")
    if Counter(gas["symbols"]) != Counter(meta["species"]):
        raise ValueError("isolated_composition_mismatch")
    if not np.allclose(clean["lattice_angstrom"], ads["lattice_angstrom"], atol=1e-5, rtol=0):
        raise ValueError("clean_lattice_mismatch")
    for role, run in (("adsorbed", ads), ("clean", clean), ("isolated", gas)):
        if not run["electronic_converged"] or not run["ionic_converged"]:
            raise ValueError(role + "_convergence_unconfirmed")
        if run["total_ev"] is None or run["electrons"] is None:
            raise ValueError(role + "_energy_or_electrons_missing")
        if run["method_issues"]:
            raise ValueError(role + "_method:" + ",".join(run["method_issues"]))
        if run["method"]["ICHARG"] >= 10:
            raise ValueError(role + "_non_self_consistent")
        if any(
            ads["potential_titles"].get(el) != title
            for el, title in run["potential_titles"].items()
        ):
            raise ValueError(role + "_potential_mismatch")
        for field, value in run["method"].items():
            if field in {"NEDOS", "LORBIT"} or (
                role == "isolated" and field in {"kpoints", "ISPIN"}
            ):
                continue
            if ads["method"][field] != value:
                raise ValueError(role + "_method_mismatch:" + field)
        if ads["corrections"] != run["corrections"]:
            raise ValueError(role + "_correction_mismatch")
    if not math.isclose(
        ads["electrons"], clean["electrons"] + gas["electrons"], abs_tol=1e-6, rel_tol=0
    ):
        raise ValueError("electron_imbalance")
    return math.fsum([ads["total_ev"], -clean["total_ev"], -gas["total_ev"]])


def estimate(points):
    import numpy as np
    from scipy.stats import rankdata

    if len(points) < 3:
        return {"reason": "insufficient_materials"}
    x, y = np.asarray(points, float).T
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return {"reason": "nonfinite_input"}
    for name, values in (("feature", x), ("energy", y)):
        if np.ptp(values) <= 1e-12 * max(1, float(np.max(np.abs(values)))):
            return {"reason": "constant_or_unresolved_" + name}
    # Scale before centering to avoid overflow in the covariance.
    sx, sy = np.max(np.abs(x)), np.max(np.abs(y))
    x, y = x / sx, y / sy
    slope = float(np.polyfit(x - x.mean(), y - y.mean(), 1)[0])
    intercept = float((y.mean() - slope * x.mean()) * sy)
    slope = float(slope * sy / sx)
    if not math.isfinite(slope) or not math.isfinite(intercept):
        return {"reason": "numerical_range_exceeded"}
    return dict(
        pearson=float(np.corrcoef(x, y)[0, 1]),
        spearman=float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]),
        slope=slope,
        intercept_ev=intercept,
    )


def association(group, feature, unit):
    pairs = defaultdict(list)
    excluded = []
    for obs, row in group:
        value = row.get(feature)
        if value is None or not math.isfinite(value):
            excluded.append(obs["sample_id"])
            continue
        key = tuple(
            obs[k] for k in ("material_id", "parent_id", "rotation_group", "configuration_id")
        )
        pairs[key].append((value, obs["delta_e_ev"]))
    repeats = {
        k[-1]: dict(
            n=len(values),
            energy_span_ev=max(y for _, y in values) - min(y for _, y in values),
            feature_span=max(x for x, _ in values) - min(x for x, _ in values),
        )
        for k, values in pairs.items()
        if len(values) > 1
    }
    counts = {}
    for name in ("configurations", "rotations", "parents", "materials"):
        counts[name] = len(pairs)
        means = {
            k: (fmean(x), fmean(y))
            for k, values in pairs.items()
            for x, y in [zip(*values, strict=True)]
        }
        pairs = defaultdict(list)
        for key, point in means.items():
            pairs[key[:-1]].append(point)
    result = estimate(list(means.values()))
    loo = []
    if "reason" not in result:
        for key in means:
            fit = estimate([p for k, p in means.items() if k != key])
            loo.append(dict(material_id=key[0], **fit))
        result["sensitivity"] = (
            "not_estimable"
            if any("reason" in r for r in loo)
            else "direction_unstable"
            if any(r["pearson"] * result["pearson"] <= 0 for r in loo)
            else "direction_retained"
        )
    return dict(
        feature=feature,
        unit=unit,
        slope_unit=f"(eV/cell)/({unit})",
        repeat_observations=len(group) - len(excluded) - counts["configurations"],
        repeats=repeats,
        observations=len(group) - len(excluded),
        excluded=excluded,
        **counts,
        **result,
        material_means={k[0]: v for k, v in means.items()},
        leave_one_material_out=loo,
    )


def identities(observations):
    owners = defaultdict(set)
    for obs in observations:
        if obs["reason"]:
            continue
        material = obs["material_id"]
        parent = obs["parent_id"]
        clean = obs["clean"]["source_sha256"].lower()
        for field in ("parent_id", "substrate_id", "rotation_group", "configuration_id"):
            owners[field, obs[field]].add(
                (material, parent, clean) if field != "substrate_id" else material
            )
        owners["clean_source", clean].add((material, parent))
        owners["configuration_rotation", obs["configuration_id"]].add(obs["rotation_group"])
        for role in ("clean", "isolated"):
            owners["reference_id", obs[role]["id"]].add(obs[role]["source_sha256"].lower())
    return sorted({field + "_conflict" for (field, _), values in owners.items() if len(values) > 1})


def structure_context(source):
    """Hash geometry in the declared lattice basis, invariant under rigid rotation."""
    import numpy as np

    symbols = source.get("symbols", [])
    lattice = np.asarray(source.get("lattice_angstrom", []), dtype=float)
    fractional = np.asarray(source.get("fractional", []), dtype=float)
    if (
        not symbols or lattice.shape != (3, 3)
        or fractional.shape != (len(symbols), 3)
        or not np.isfinite(lattice).all() or not np.isfinite(fractional).all()
    ):
        return None
    wrapped = np.mod(np.round(np.mod(fractional, 1), 8), 1)
    payload = {
        "cell_metric": (np.round(lattice @ lattice.T, 8) + 0.0).tolist(),
        "sites": sorted((symbol, *position) for symbol, position in zip(symbols, wrapped, strict=True)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


GEOMETRY_SITE_TOLERANCE_ANGSTROM = 1e-4


def within_geometry_tolerance(residuals, tolerance):
    """Test whether one common translation can absorb the mapped roundoff."""
    import numpy as np
    from scipy.optimize import minimize

    scaled = np.asarray(residuals) / tolerance
    if np.linalg.norm(scaled, axis=1).max() <= 1:
        return True

    def margin(offset):
        return 1 - np.sum((scaled + offset) ** 2, axis=1)

    start = -scaled.mean(axis=0)
    if margin(start).min() >= -1e-9:
        return True
    fit = minimize(
        lambda shift: float(shift @ shift), start, method="SLSQP",
        jac=lambda shift: 2 * shift,
        constraints={"type": "ineq", "fun": margin, "jac": lambda shift: -2 * (scaled + shift)},
        options={"maxiter": 24, "ftol": 1e-10},
    )
    return bool(margin(fit.x).min() >= -1e-9)


def same_periodic_geometry(left, right):
    """Match ordered lattice vectors and species after a shared origin shift."""
    import numpy as np
    from pymatgen.core import Lattice
    from scipy.optimize import linear_sum_assignment

    left_basis = np.asarray(left["lattice_angstrom"])
    right_basis = np.asarray(right["lattice_angstrom"])
    if not np.allclose(left_basis @ left_basis.T, right_basis @ right_basis.T, atol=1e-5, rtol=1e-8):
        return False
    if np.linalg.det(left_basis) * np.linalg.det(right_basis) <= 0:
        return False
    lattice = Lattice(left_basis)
    a, b = np.asarray(left["fractional"]), np.asarray(right["fractional"])
    left_symbols, right_symbols = (np.asarray(source["symbols"]) for source in (left, right))
    composition = Counter(left["symbols"])
    if composition != Counter(right["symbols"]):
        return False
    species = sorted(composition, key=lambda element: (composition[element], element))
    a_sites = {element: a[left_symbols == element] for element in species}
    b_sites = {element: b[right_symbols == element] for element in species}
    anchor = species[0]
    tolerance = GEOMETRY_SITE_TOLERANCE_ANGSTROM
    for position in b_sites[anchor]:
        shift = a_sites[anchor][0] - position
        assignments = []
        for element in species:
            before, after = a_sites[element], b_sites[element] + shift
            distances = lattice.get_all_distances(before, after)
            outside = distances > tolerance
            rows, columns = linear_sum_assignment(outside)
            if outside[rows, columns].any():
                # A single anchored atom can carry its own coordinate roundoff.
                # Keep only assignments that can still fit inside twice the tolerance.
                outside = distances > 2 * tolerance
                rows, columns = linear_sum_assignment(np.where(outside, 4 * tolerance * len(before), distances))
            if outside[rows, columns].any():
                break
            assignments.extend(zip(before[rows], after[columns], distances[rows, columns], strict=True))
        else:
            if all(distance <= tolerance for _, _, distance in assignments):
                return True
            residuals = []
            for before, after, _ in assignments:
                _, image = lattice.get_distance_and_image(before, after)
                residuals.append((after + image - before) @ left_basis)
            if within_geometry_tolerance(residuals, tolerance):
                return True
    return False


def cross_group_geometry_conflicts(observations, group_fields, sources):
    source_owners = defaultdict(list)
    candidates = defaultdict(list)
    for observation in observations:
        if all(observation.get(field) is None for field in group_fields):
            continue
        source_owners[observation["source_sha256"].lower()].append(observation)
        if observation.get("reason") or not observation.get("structure_fingerprint"):
            continue
        source = sources[observation["sample_id"]]
        method = {key: value for key, value in source["method"].items() if key != "species_order"}
        if source["method"].get("species_order") and source["method"].get("LDAU"):
            method["species_order"] = source["method"]["species_order"]
        signature = json.dumps(
            [Counter(source["symbols"]), method, source["corrections"], source["potential_titles"]],
            sort_keys=True,
        )
        candidates[signature].append(observation)
    def crosses_groups(group):
        return any(
            len({item[field] for item in group if item.get(field) is not None}) > 1
            for field in group_fields
        )

    conflicts = {
        f'{item["sample_id"]}:cross_group_same_adsorbed_source'
        for group in source_owners.values()
        if crosses_groups(group)
        for item in group
    }
    for group in candidates.values():
        for index, left in enumerate(group):
            for right in group[:index]:
                if not crosses_groups((left, right)):
                    continue
                if same_periodic_geometry(sources[left["sample_id"]], sources[right["sample_id"]]):
                    for item in (left, right):
                        conflicts.add(f'{item["sample_id"]}:cross_group_same_adsorbed_geometry')
    return sorted(conflicts)


def metal_fit(fit, group, tolerance):
    from itertools import combinations, permutations

    import numpy as np

    materials = {o["material_id"]: o["element"] for o, _ in group}
    by_element = defaultdict(list)
    for material, point in fit["material_means"].items():
        by_element[materials[material]].append(point)
    means = {
        el: [fmean(v) for v in zip(*pts, strict=True)] for el, pts in sorted(by_element.items())
    }
    result = estimate(list(means.values()))
    result.update(means=means, metals=len(means), near_degenerate_ev=tolerance)
    if tolerance is not None:
        result["near_degenerate"] = [
            [a, b] for a, b in combinations(means, 2) if abs(means[a][1] - means[b][1]) <= tolerance
        ]
    if "reason" in result:
        return result
    result["leave_one_out"] = {
        el: estimate([p for k, p in means.items() if k != el]) for el in means
    }
    x, y = np.array(list(means.values())).T
    x = x - x.mean()
    y = y - y.mean()
    x /= np.linalg.norm(x)
    y /= np.linalg.norm(y)
    observed = abs(x @ y)
    exact = len(y) <= 7
    rng = np.random.default_rng(0)
    draws = permutations(y) if exact else (rng.permutation(y) for _ in range(9999))
    extreme = sum(abs(x @ p) >= observed - 1e-12 for p in draws)
    n = math.factorial(len(y)) if exact else 9999
    result.update(
        permutation_p=float((extreme + int(not exact)) / (n + int(not exact))),
        permutations=n,
        exact=exact,
        seed=None if exact else 0,
    )
    return result


def endpoint_review(
    root: Path, endpoint: JsonDict, adsorbate: list[int], final: JsonDict, final_digest: str,
) -> JsonDict:
    """Recheck both local files against the initial declaration and XML structure check."""
    from chem_compute_vasp.calculation_analysis import compare_geometry_text
    from chem_compute_vasp.endpoint_identity import classify_endpoint

    def structure(ref: JsonDict, digest: str) -> str:
        path: Path = (root / ref["path"]).resolve()
        if (
            not path.is_relative_to(root) or path.name.upper().startswith("POTCAR")
            or not path.is_file() or not 0 < path.stat().st_size <= 8_000_000
        ):
            raise ValueError("endpoint_structure_invalid")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest.lower():
            raise ValueError("endpoint_structure_digest_mismatch")
        text = raw.decode("utf-8")
        lines = text.splitlines()
        if len(lines) < 8 or not lines[5].split() or lines[5].split()[0].isdigit():
            raise ValueError("endpoint_explicit_elements_required")
        return text

    initial = endpoint["initial"]
    spec = {k: endpoint[k] for k in (
        "periodic_boundary_flags", "surface_contact", "bonds", "hydrogen_owners"
    ) if k in endpoint}
    spec["adsorbate_indices_1based"] = adsorbate
    geometry = compare_geometry_text(
        structure(initial, initial["sha256"]), structure(final, final_digest), spec
    )
    return {
        **classify_endpoint(geometry, spec),
        "surface_contact": geometry.get("surface_contact"),
        "bonds": geometry.get("bonds", []),
        "hydrogen_assignments": geometry.get("hydrogen_assignments", []),
    }


def study(root, config, base, metadata, audit, rows, units, dataset_blockers, *, final_structures=None):
    sources = {s["id"]: s for s in base["sources"]}
    observations = []
    cache = {}
    blockers = []
    for key in base["feature_matrix"]["samples"]:
        spec = config["files"].get(key, {}).get("energy")
        meta = metadata[key]
        obs = dict(
            sample_id=key,
            source_sha256=audit[key]["source_sha256"],
            **meta,
            delta_e_ev=None,
            reason=None,
        )
        observations.append(obs)
        try:
            if not spec or "species" not in meta:
                raise ValueError("missing_energy_or_adsorption_metadata")
            obs.update(spec)
            if not math.isfinite(spec["coverage_ml"]) or spec["coverage_ml"] <= 0:
                raise ValueError("invalid_coverage")
            for field in (
                "parent_id",
                "substrate_id",
                "configuration_id",
                "material_id",
                "rotation_group",
                "site_label",
            ):
                if (
                    not obs[field].strip()
                    or obs[field].strip() != obs[field]
                    or obs[field].lower() in {"unknown", "n/a", "?"}
                ):
                    raise ValueError("invalid_" + field)
            if key not in sources:
                raise ValueError("missing_adsorbed_xml")
            if "adsorption" in audit[key]["issues"]:
                raise ValueError(audit[key]["issues"]["adsorption"])
            checks = base.get("source_checks", {}).get(key, {})
            ads = sources[key]
            alignment = obs["dos_energy_alignment"] = ads.get("dos_energy_alignment", {})
            if "metal_site" in config["study"]:
                from pymatgen.core import Element

                symbols = {
                    s
                    for site in audit[key]["resolved_sites"]
                    if site["site"] == config["study"]["metal_site"]
                    for s in site["species"]
                }
                if len(symbols) != 1 or not Element(next(iter(symbols))).is_metal:
                    raise ValueError("unique_metal_site_required")
                obs["element"] = symbols.pop()
            clean = reference(root, spec["clean"], cache, config.get("incremental", False))
            gas = reference(root, spec["isolated"], cache, config.get("incremental", False))
            obs["structure_fingerprint"] = structure_context(ads)
            obs["clean_structure_fingerprint"] = structure_context(clean)
            obs["isolated_structure_fingerprint"] = structure_context(gas)
            obs["terms_ev"] = [r["total_ev"] for r in (ads, clean, gas)]
            if alignment.get("status") != "matched":
                raise ValueError(alignment.get("reason", "dos_energy_frame_unavailable"))
            if checks.get("structure", {}).get("status") != "matched":
                raise ValueError("adsorbed_structure_unchecked")
            # Keep the raw terms for review, but do not assign a difference to
            # a task or site contradicted by its supplied receipt.
            if "receipt" in checks and checks["receipt"].get("status") != "matched":
                raise ValueError("adsorbed_receipt:" + checks["receipt"].get("reason", "unchecked"))
            if "endpoint" in spec:
                obs["initial_sha256"] = spec["endpoint"]["initial"]["sha256"].lower()
                obs["final_sha256"] = checks["structure"]["sha256"]
                review = endpoint_review(
                    root, spec["endpoint"], meta["atoms"], (final_structures or {})[key],
                    obs["final_sha256"],
                )
                obs["endpoint_identity"] = review
                obs["endpoint_classification"] = review["classification"]
                obs["contact_state"] = (review["surface_contact"] or {}).get("state")
                if review["retain_original_label"] is not True:
                    issue = review["changes"] or review["evidence_gaps"] or review["geometry_blockers"]
                    raise ValueError("adsorbed_endpoint:" + issue[0])
            obs["delta_e_ev"] = difference(ads, clean, gas, meta)
        except Exception as exc:
            obs["reason"] = str(exc)[:200]
            blockers.append(key + ":" + obs["reason"])
    conflicts = identities(observations)
    metal_site = config["study"].get("metal_site")
    if metal_site:
        owners = {}
        for o in observations:
            if (
                not o["reason"]
                and owners.setdefault(o["material_id"], o["element"]) != o["element"]
            ):
                conflicts.append("material_spans_metals")
    blockers.extend(conflicts)
    groups = defaultdict(list)
    matrix = base["feature_matrix"]
    if not matrix["method_compatibility_verified"]:
        blockers.append("method_" + base["compatibility"]["status"])
    elif not conflicts:
        for obs, row in zip(observations, rows, strict=True):
            if obs["reason"]:
                continue
            key = (
                obs["isolated"]["source_sha256"].lower(),
                obs["site_label"],
                obs["coverage_ml"],
                json.dumps(sources[obs["sample_id"]]["corrections"], sort_keys=True),
            )
            groups[key].append((obs, row))
    if len(groups) > 1:
        blockers.append("mixed_reference_site_coverage_or_corrections")
    associations = []
    collinearity = []
    for (ref, site, coverage, corrections), group in groups.items():
        previous = {}
        for feature in config["study"]["features"]:
            if feature not in units:
                blockers.append("unknown_feature:" + feature)
                continue
            fit = association(group, feature, units[feature])
            if metal_site:
                metal = metal_fit(fit, group, config["study"].get("near_degenerate_ev"))
                fit["by_metal"] = metal
                if "reason" in metal:
                    blockers.append(feature + ":metal:" + metal["reason"])
                for name, other in previous.items():
                    shared = sorted(set(other) & set(metal["means"]))
                    cross = estimate([(other[k][0], metal["means"][k][0]) for k in shared])
                    collinearity.append(
                        dict(
                            features=[name, feature],
                            metals=shared,
                            pearson=cross.get("pearson"),
                            reason=cross.get("reason"),
                            samples=[o["sample_id"] for o, _ in group],
                        )
                    )
                previous[feature] = metal["means"]
            fit["stratum"] = dict(
                isolated_sha256=ref,
                site=site,
                coverage_ml=coverage,
                corrections=json.loads(corrections),
            )
            fit["samples"] = [o["sample_id"] for o, _ in group]
            associations.append(fit)
            if "reason" in fit:
                blockers.append(feature + ":" + fit["reason"])
    labels = []
    ml_blockers = blockers + dataset_blockers
    paired_group = config.get("paired_training", {}).get("leave_out_by")
    group_fields = ("parent_id", paired_group) if paired_group else ("parent_id",)
    ml_blockers.extend(cross_group_geometry_conflicts(observations, group_fields, sources))
    vectors = set()
    for src, values in zip(matrix["provenance"], matrix["values"], strict=True):
        identity = (tuple(values), tuple(tuple(s["species"]) for s in src["resolved_sites"]))
        if identity in vectors:
            ml_blockers.append("duplicate_feature_vector:" + src["id"])
        vectors.add(identity)
    eligibility = {}
    if metal_site:
        for element in sorted({o["element"] for o in observations if not o["reason"]}):
            members = [o for o in observations if not o["reason"] and o["element"] == element]
            eligibility[element] = len({o["material_id"] for o in members})
    if any(a["repeat_observations"] for a in associations):
        ml_blockers.append("aggregate_replicates_before_training")
    if not ml_blockers and groups:
        settings = hashlib.sha256(
            json.dumps(
                [matrix["provenance"][0]["method"], next(iter(groups))], sort_keys=True
            ).encode()
        ).hexdigest()
        for obs in observations:
            labels.append(
                dict(
                    **{
                        k: obs[k]
                        for k in (
                            "sample_id",
                            "source_sha256",
                            "task_id",
                            "material_id",
                            "parent_id",
                            "rotation_group",
                        )
                    },
                    label=obs["delta_e_ev"],
                    **({"element": obs["element"]} if metal_site else {}),
                    reference="isolated:" + obs["isolated"]["source_sha256"].lower(),
                    settings_hash=settings,
                )
            )
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    fields = [
        "sample_id",
        "task_id",
        "source_sha256",
        "material_id",
        "substrate_id",
        "parent_id",
        "configuration_id",
        "rotation_group",
        "site_label",
        "coverage_ml",
        "delta_e_ev",
        "reason",
    ]
    if any("endpoint" in o for o in observations):
        fields.extend(["initial_sha256", "final_sha256", "endpoint_classification", "contact_state"])
    if metal_site:
        fields.append("element")
    features = [name for name in config["study"]["features"] if name in units]
    writer.writerow(
        [
            *fields,
            "clean_sha256",
            "isolated_sha256",
            "adsorbed_ev",
            "clean_ev",
            "isolated_ev",
            *features,
        ]
    )
    for obs, row in zip(observations, rows, strict=True):
        writer.writerow(
            [
                *(obs.get(k) for k in fields),
                *(obs.get(r, {}).get("source_sha256") for r in ("clean", "isolated")),
                *obs.get("terms_ev", [None] * 3),
                *(row.get(k) for k in features),
            ]
        )
    content = output.getvalue()
    return dict(
        summary=dict(
            blockers=sorted(set(blockers)),
            observations=len(observations),
            valid_energies=sum(not o["reason"] for o in observations),
            strata=len(groups),
            labels=len(labels),
            ml_blockers=sorted(set(ml_blockers)),
        ),
        associations=associations,
        collinearity=collinearity,
        observations_csv=content,
        feature_units={name: units[name] for name in features},
        sha256=hashlib.sha256(content.encode()).hexdigest(),
        ml_handoff=dict(
            independent_material_counts=eligibility,
            insufficient_for_element_cv=[e for e, count in eligibility.items() if count < 2],
            **({"leave_out_by": "element"} if metal_site else {}),
            labels=labels,
            target=dict(name="delta_e_ev", unit="eV/cell", source="vasp.final_energy.v1"),
            training_ready=False,
            blockers=sorted(set(ml_blockers)),
        ),
        scope="Descriptive only. Equal-weight means within configuration, rotation, parent, material. Minimum 3 materials per estimate. Declared IDs and coverage; spin ground state, isolation and independence not verified.",
        observations=observations,
        convention="Vasprun.final_energy: adsorbed - clean - one isolated adsorbate (eV/cell)",
        scientifically_qualified=False,
    )
