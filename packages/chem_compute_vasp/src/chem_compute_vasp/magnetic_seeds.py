"""Collinear MAGMOM seeds from the teacher-authorized MAGMOM.py lookup table."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from importlib.resources import files
from itertools import combinations
from pathlib import Path
from typing import Any

from chem_compute_vasp.execution_settings import OutcarSettings

_TABLE = "DFT+U-5-7.csv"
_TABLE_SHA256 = "16228fddc96a928459c340d4ea3ba2d6739829b73a2bf661a277e5b2e0e4b822"


def magmom_blocker(
    tags: Mapping[str, object], atom_count: int, vasp_version: str | None = None,
    *, expected_collinear: list[float] | None = None,
) -> str | None:
    """Count components and optionally check a selected seed without expanding n*value."""
    if "MAGMOM" not in tags:
        return "expected_magmom_missing" if expected_collinear is not None else None
    spinor = any(
        str(tags.get(tag, "")).strip().strip(".").upper() in {"TRUE", "T", "1", "YES"}
        for tag in ("LSORBIT", "LNONCOLLINEAR")
    )
    if expected_collinear is not None:
        if spinor or str(tags.get("ISPIN", "")).strip() != "2":
            return "expected_collinear_ispin2"
        if (len(expected_collinear) != atom_count or
                any(type(x) not in (float, int) or not math.isfinite(x) for x in expected_collinear)):
            return "expected_magmom_invalid"
    count = 0
    first_difference = None
    for field in str(tags["MAGMOM"]).split():
        match = re.fullmatch(
            r"(?:(\d+)\*)?([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)", field
        )
        if not match or not math.isfinite(float(match[2].lower().replace("d", "e"))):
            return "magmom_invalid_value"
        try:
            repeat = int(match[1] or "1")
        except ValueError:
            return "magmom_invalid_value"
        if repeat <= 0:
            return "magmom_invalid_value"
        if expected_collinear is not None and first_difference is None:
            actual = float(match[2].lower().replace("d", "e"))
            for index in range(count, min(count + repeat, atom_count)):
                expected = expected_collinear[index]
                # magnetic_candidate formats manual seeds to eight significant digits.
                if actual not in (expected, float(f"{expected:.8g}")):
                    first_difference = index
                    break
        count += repeat
    if count != atom_count * (3 if spinor else 1):
        return "magmom_count_mismatch"
    if first_difference is not None:
        return f"magmom_mismatch_at_zero_based_site:{first_difference}"
    # The LNONCOLLINEAR manual explicitly identifies this release.
    if spinor and vasp_version == "6.5.0" and str(tags.get("ISPIN", "")).strip() == "2":
        return "vasp_6_5_0_noncollinear_ispin2_magmom"
    return None


def spin_start_review(tags: Mapping[str, str], conflicts: set[str]) -> dict[str, Any] | None:
    """Review collinear MAGMOM initialization controls, not execution or site identity."""
    if "MAGMOM" not in tags or any(
        tags.get(key, "").strip(".").upper() in {"TRUE", "T", "1", "YES"}
        for key in ("LSORBIT", "LNONCOLLINEAR")
    ):
        return None
    controls = {key: tags.get(key) for key in ("ISPIN", "ISTART", "ICHARG")}
    if conflicts.intersection({*controls, "MAGMOM", "LSORBIT", "LNONCOLLINEAR"}):
        status = "conflicting_spin_start_tags"
    elif controls["ISPIN"] != "2":
        status = "magmom_requires_collinear_ispin2"
    elif controls["ICHARG"] in {"10", "11", "12"}:
        status = "fixed_density_not_independent_scf"
    elif controls["ISTART"] == "0" and controls["ICHARG"] == "2":
        status = "fresh_start_requested"
    elif controls["ISTART"] in {"1", "2", "3"} or controls["ICHARG"] == "1":
        status = "review_magnetic_checkpoint"
    else:
        status = "independent_spin_start_not_explicit"
    return {
        "status": status, "incar": controls,
        "scope": "INCAR only; checkpoint contents, actual initialization and final moments not verified.",
        "guidance": "For independent collinear SCF seeds use separate directories and explicit "
                    "ISPIN=2, ISTART=0, ICHARG=2. On magnetic restart MAGMOM sets symmetry, "
                    "not new moments. ICHARG=1 with a verified nonmagnetic CHGCAR is distinct.",
    }


def element_table_magmom(symbols: Sequence[str], counts: Sequence[int]) -> dict[str, Any]:
    with files("chem_compute_vasp").joinpath(_TABLE).open("r", encoding="gbk") as stream:
        rows = csv.DictReader(stream)
        moments: dict[str, str] = {}
        for row in rows:
            for symbol in row["元素"].split():
                moments.setdefault(symbol, row["MAGMOM"].strip())

    source = {"source": _TABLE, "sha256": _TABLE_SHA256, "requires_review": True}
    if not symbols or len(symbols) != len(counts):
        return {"status": "unavailable", "reason": "poscar_element_counts_unavailable", **source}
    missing = sorted({symbol for symbol in symbols if not moments.get(symbol)})
    if missing:
        return {"status": "unavailable", "missing_elements": missing, **source}
    recommended = " ".join(
        f"{count}*{moments[symbol]}" for symbol, count in zip(symbols, counts, strict=True)
    )
    return {
        "status": "candidate",
        "recommended": recommended,
        "spin_mode": "collinear",
        "moments_mu_b": [
            float(moments[symbol])
            for symbol, count in zip(symbols, counts, strict=True)
            for _ in range(count)
        ],
        **source,
    }


def compare_spin_seeds(
    workdirs: Sequence[Path], indices: Sequence[int], tolerance_ev: float
) -> dict[str, Any]:
    """Compare fixed-geometry collinear spin starts. Keep all solutions and failures."""
    return _compare_spin_seeds(workdirs, indices, tolerance_ev, retained=None)


def _collinear_seed(declared: Mapping[str, str], atom_count: int) -> list[float]:
    """Expand only after checking the exact count, including Fortran exponents."""
    if issue := magmom_blocker(declared, atom_count):
        raise ValueError(issue)
    values = []
    for token in declared.get("MAGMOM", "").split():
        repeat, _, value = token.rpartition("*")
        values.extend([float(value.upper().replace("D", "E"))] * int(repeat or 1))
    return values


def _projected_order(seed: Sequence[float], moments: Sequence[float]) -> dict[str, Any]:
    """Describe the printed site signs. The cell integral is not a local moment."""
    lost, reversed_sites, gained = [], [], []
    for site, (start, final) in enumerate(zip(seed, moments, strict=True), 1):
        if start and not final:
            lost.append(site)
        elif final and not start:
            gained.append(site)
        elif start and (start < 0) != (final < 0):
            reversed_sites.append(site)
    seeded = sum(value != 0 for value in seed)
    if not seeded:
        change = "polarized_from_zero" if gained else "zero_at_print_precision"
    elif not any(moments):
        change = "collapsed"
    elif len(lost) == seeded or 0 < len(reversed_sites) < seeded - len(lost):
        change = "reordered"
    elif lost:
        change = "partial_collapse"
    elif reversed_sites:
        change = "seeded_signs_reversed" if gained else "global_reversal"
    else:
        change = "induced_moments" if gained else "retained"
    return {
        "state_change": change,
        "zeroed_sites_1based": lost,
        "sign_reversed_sites_1based": reversed_sites,
        "polarized_sites_1based": gained,
    }


def _projection_vs_first(first: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Compare printed endpoint vectors, independently of MAGMOM and energy ranking."""
    for name, run in (("first", first), ("current", row)):
        if "reason" in run:
            return {"relation": "unknown", "source": name, "reason": run["reason"]}
        if run["species_check"] != "matched":
            return {"relation": "unknown", "source": name, "reason": "unverified_species_order"}
    if first["input_sha256"]["POSCAR"] != row["input_sha256"]["POSCAR"]:
        return {"relation": "unknown", "reason": "different_poscar_identity"}
    before, after = first["final_projected_mu_b"], row["final_projected_mu_b"]
    changes = _projected_order(before, after)
    magnitudes = [
        i for i, (a, b) in enumerate(zip(before, after, strict=True), 1) if abs(a) != abs(b)
    ]
    if not any(before) and not any(after):
        relation = "both_zero_at_print_precision"
    elif before == after:
        relation = "identical_printed_projections"
    elif not magnitudes and changes["state_change"] == "global_reversal":
        relation = "opposite_printed_projections"
    else:
        relation = "different_printed_projections"
    return {
        "relation": relation, "sign_change": changes.pop("state_change"),
        "changed_magnitudes_1based": magnitudes, **changes,
    }


def _static_spin_output(
    directory: Path,
) -> tuple[dict[str, Any], OutcarSettings, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Use one byte stream for terminal energy, geometry, method and local moments."""
    from chem_compute_vasp.magnetic_observation import magnetization_collector
    from chem_compute_vasp.text_output import stream_outcar_summary

    log = OutcarSettings()
    collect, finish = magnetization_collector(collinear=True, static_comparison=True)

    def observe(block: str) -> None:
        log.consume(block)
        collect(block)

    summary = stream_outcar_summary(
        directory / "OUTCAR", observe=observe, capture_relaxation_step=True,
        health_options={},
    )
    return summary, log, finish


def _static_projection(
    directory: Path, poscar: str, summary: dict[str, Any], observation: dict[str, Any],
    indices: Sequence[int], seed: Sequence[float],
) -> dict[str, Any]:
    from pymatgen.io.vasp.inputs import Poscar

    from chem_compute_vasp.calculation_analysis import _check_relaxation_geometry
    from chem_compute_vasp.parse import collected_structure_issues

    step = summary["final_ionic_step"]
    if (
        not step.get("force_table_is_final")
        or len(seed) != summary["force_row_count"]
        or _check_relaxation_geometry(dict(step), poscar, poscar, allow_cell_change=False)
    ):
        raise ValueError("static_geometry_or_seed_length_mismatch")
    endpoint = directory / "CONTCAR"
    if endpoint.is_file() and endpoint.stat().st_size:
        final = endpoint.read_text(encoding="utf-8")
        if collected_structure_issues(final, poscar) or _check_relaxation_geometry(
            dict(step), poscar, final, allow_cell_change=False,
        ):
            raise ValueError("static_contcar_mismatch")
    moments = observation["moments_mu_b"]
    symbols = [site.species_string for site in Poscar.from_str(poscar, read_velocities=False).structure]
    executed = observation["outcar_species"]
    if executed is not None and executed != symbols:
        raise ValueError("magnetic_source_species_mismatch")
    if len(moments) != len(symbols) or max(indices) > len(moments):
        raise ValueError("fragment_or_magnetization_size_mismatch")
    sites = {str(i): moments[i - 1] for i in indices}
    return {
        "species": symbols,
        "species_check": "matched" if executed is not None else "not_observed",
        "table_count_final_iteration": observation["table_count_final_iteration"],
        "projection_table_format": observation["projection_table_format"],
        "opposite_site_signs": min(moments) < 0 < max(moments),
        "final_projected_mu_b": moments,
        "sites_mu_b": sites,
        "fragment_moment_mu_b": math.fsum(sites.values()),
    }


def _effective_spin_method(log: OutcarSettings, xml: dict[str, Any] | None) -> dict[str, str]:
    """Defaults absent from both INCARs can still invalidate a spin-only control."""
    from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches
    from chem_compute_vasp.execution_settings import within_print_resolution

    parsed = (xml or {}).get("method_settings", {})
    parameters = parsed.get("parameters", {})
    prior = parsed.get("prior", {}).get("parameters", {})
    required = {"ISTART": "0", "ICHARG": "2", "NSW": "0",
                "ISPIN": "2", "LSORBIT": "F", "LNONCOLLINEAR": "F"}
    effective: dict[str, str] = {}
    for key in (*required, "NELECT", "NUPDOWN", "ENCUT", "ISMEAR", "SIGMA", "LDAU", "LDAUU",
                "LDAUL", "LDAUJ", "LDAUTYPE", "LHFCALC", "HFSCREEN", "AEXX",
                "GGA", "METAGGA", "LORBIT", "ISYM", "LASPH", "LDIPOL", "IDIPOL",
                "DIPOL", "IVDW", "ADDGRID", "PREC", "EDIFF"):
        # check_executed_method checks declared tags; a repeated default can
        # still contradict the last value. ENMAX is a cutoff alias only in XML.
        aliases = ("ENMAX", "ENCUT") if key == "ENCUT" else (key,)
        xml_values = [parameters[tag] for tag in aliases if tag in parameters]
        xml_values.extend(v for tag in aliases for v in prior.get(tag, []))
        text = log.parameters.get(key)
        if (
            any(not outcar_method_setting_matches(key, xml_values[0], v) for v in xml_values[1:])
            or any(not outcar_method_setting_matches(key, log.parameters[key], v)
                   for v in log.prior_parameters.get(key, []))
        ):
            raise ValueError(f"spin_output_method_conflict:{key}")
        if key in required:
            for observed in (log.parameters, parameters):
                if key in observed and not outcar_method_setting_matches(key, required[key], observed[key]):
                    raise ValueError("executed_static_collinear_fresh_start_required")
            continue
        value = xml_values[0] if xml_values else text
        if value is None:
            continue
        if (
            text is not None and not outcar_method_setting_matches(key, value, text)
            and not within_print_resolution(key, value, text, "outcar.parameters")
        ):
            raise ValueError(f"spin_output_method_conflict:{key}")
        effective[key] = value
    return effective


def _compare_spin_seeds(
    workdirs: Sequence[Path], indices: Sequence[int], tolerance_ev: float, *,
    retained: Mapping[Path, Mapping[str, str]] | None,
) -> dict[str, Any]:
    """The project adapter alone supplies current, independently verified file identities."""
    from pymatgen.io.vasp.inputs import Incar

    from chem_compute_vasp.calculation_analysis import (
        check_executed_method,
        incar_values,
        outcar_method_setting_matches,
    )
    from chem_compute_vasp.force_metrics import poscar_mask_text
    from chem_compute_vasp.terminal_energy import local_comparison_records

    if (
        isinstance(tolerance_ev, bool) or not math.isfinite(tolerance_ev) or tolerance_ev < 0
        or len({p.resolve() for p in workdirs}) != len(workdirs)
    ):
        raise ValueError("unique_spin_runs_and_nonnegative_tolerance_required")
    if not indices or any(type(i) is not int or i < 1 for i in indices) or len(set(indices)) != len(indices):
        raise ValueError("unique_one_based_fragment_indices_required")
    rows = []
    fingerprints: list[dict[str, object]] = []
    effective: list[dict[str, str]] = []
    blocked = []
    for directory in workdirs:
        entry: dict[str, Any] = {
            "workdir": str(directory),
            "delta_energy_ev": None,
            "near_degenerate": None,
            "scf_status": "unknown",
            "state_change": "unknown",
        }
        rows.append(entry)
        fingerprints.append({})
        effective.append({})
        try:
            bound = retained[directory] if retained is not None else None
            structure = (directory / "POSCAR").read_bytes()
            incar = (directory / "INCAR").read_bytes()
            poscar, raw = structure.decode(), incar.decode()
            if bound is not None and hashlib.sha256(incar).hexdigest() != bound["INCAR"]:
                raise ValueError("project_spin_input_mismatch")
            duplicates: set[str] = set()
            declared = incar_values(raw, conflicts=duplicates)
            seed = _collinear_seed(declared, len(poscar_mask_text(poscar)))
            settings = Incar.from_str(raw)
            settings.pop("MAGMOM", None)
            settings.pop("SYSTEM", None)
            fingerprints[-1] = dict(settings)
            hashes = {"POSCAR": hashlib.sha256(structure).hexdigest()}
            entry["input_sha256"] = hashes
            for name in ("KPOINTS", "POTCAR"):
                path = directory / name
                if bound is not None and name == "POTCAR" and not path.is_symlink() and not path.exists():
                    hashes[name] = bound[name]
                    entry["potential_source"] = "retained_remote_preparation"
                    continue
                if not path.is_file() or path.stat().st_size == 0:
                    entry.setdefault("unavailable_inputs", []).append(name)
                    blocked.append("input_identity_incomplete")
                    continue
                with path.open("rb") as source:
                    hashes[name] = hashlib.file_digest(source, "sha256").hexdigest()
            if bound is not None:
                if any(hashes.get(name) != bound[name] for name in ("POSCAR", "KPOINTS", "POTCAR")):
                    raise ValueError("project_spin_input_mismatch")
                entry.setdefault("potential_source", "verified_local_file")
            if (
                settings.get("ISPIN") != 2
                or settings.get("LSORBIT")
                or settings.get("LNONCOLLINEAR")
                or settings.get("NSW", 0) != 0
                or not seed
            ):
                raise ValueError("explicit_collinear_static_seed_required")
            entry["seed_mu_b"] = seed
            summary, log, finish = _static_spin_output(directory)
            health = summary["trajectory_health"]
            entry["execution"] = health["execution"]
            entry["outcar_sha256"] = summary.get("source_sha256")
            if health["latest_frame_confirmed"] and summary["source_unchanged"]:
                converged = health["endpoint_scf_converged"]
                if converged is True and not summary["electronic_cycles"]["last_cycle_converged"]:
                    converged = None
                entry["scf_status"] = {True: "converged", False: "unconverged", None: "unknown"}[converged]
                entry["energy_sigma0_ev"] = summary.get("energy_sigma0_ev")
            if (
                not summary["completed"]
                or not summary["source_unchanged"]
                or summary["error_markers"]
                or not health["latest_frame_confirmed"]
                or summary["run_header_count"] > 1
                or health["complete_steps"] != 1
                or summary["electronic_cycles"]["cycles"] != 1
                or summary["last_ionic_iteration"] != 1
            ):
                raise ValueError("completed_static_scf_required")
            if entry["scf_status"] != "converged":
                raise ValueError("static_scf_" + entry["scf_status"])
            frame = health["segments"][0]["frames"][0]
            entry["cell_moment_mu_b"] = frame["cell_magnetization_mu_b"]
            review, xml = local_comparison_records(directory, summary)
            entry["terminal_energy_review"] = review
            if bound is not None and (
                summary.get("source_sha256") != bound["OUTCAR"]
                or review.get("oszicar_sha256") != bound["OSZICAR"]
                or review.get("vasprun_sha256") != bound["vasprun.xml"]
                or xml is None
                or xml.get("energy_sigma0_ev") is None
                or xml.get("free_energy_ev") is None
            ):
                raise ValueError("project_spin_output_incomplete_or_mismatched")
            method = check_executed_method(declared, log, summary["ionic_settings"], xml, duplicate_keys=duplicates)
            entry["method_check"] = method
            if review["blockers"] or method["conflicts"]:
                raise ValueError("inconsistent_static_output_evidence")
            if bound is not None:
                entry["kpoints"] = health["kpoints"]
                if health["kpoints"]["status"] != "consistent":
                    raise ValueError("project_spin_mesh_not_verified")
                if settings.get("ISTART") != 0 or settings.get("ICHARG") != 2:
                    raise ValueError("project_spin_fresh_start_required")
                if method["status"] != "matched":
                    raise ValueError("project_spin_method_not_verified")
            if settings.get("ISTART", 0) != 0 or settings.get("ICHARG", 2) != 2:
                raise ValueError("spin_fresh_start_required")
            effective[-1] = _effective_spin_method(log, xml)
            entry.update(_static_projection(directory, poscar, summary, finish(summary), indices, seed))
            if entry["energy_sigma0_ev"] is None or entry["cell_moment_mu_b"] is None:
                raise ValueError("spin_or_energy_evidence_missing")
            if health["kpoints"]["status"] == "mismatch":
                raise ValueError("kpoints_mismatch")
        except (OSError, ValueError, TypeError, IndexError, KeyError, RuntimeError, OverflowError) as exc:
            entry["reason"] = str(exc)
            blocked.append("spin_seed_evidence_incomplete")
    copies = Counter(row["outcar_sha256"] for row in rows if row.get("outcar_sha256"))
    for row in rows:
        if copies[row.get("outcar_sha256")] > 1:
            row.setdefault("reason", "duplicate_spin_output")
            blocked.append("duplicate_spin_output")
        elif "reason" not in row:
            row["seed_evidence"] = (
                "parameters_matched" if "MAGMOM" in row["method_check"]["checked"]
                else "echo_matched" if "MAGMOM" in row["method_check"]["echo_only"] else "incar_only"
            )
            if row["seed_evidence"] != "incar_only":
                row.update(_projected_order(row["seed_mu_b"], row["final_projected_mu_b"]))
    for row in rows[1:]:
        row["projection_vs_first"] = _projection_vs_first(rows[0], row)
    differences: dict[str, list[object]] = {}
    for key in sorted(set().union(*effective)):
        observed_values = [record.get(key) for record in effective]
        known = [value for value in observed_values if value is not None]
        if any(not outcar_method_setting_matches(key, known[0], value) for value in known[1:]):
            differences[f"executed_method.{key}"] = list(observed_values)
        elif any(value is None and "reason" not in row for row, value in zip(rows, observed_values, strict=True)):
            blocked.append("executed_spin_method_incomplete")
    for group, records in (
        ("INCAR", fingerprints),
        ("execution", [row.get("execution", {}) for row in rows]),
        ("input_sha256", [row.get("input_sha256", {}) for row in rows]),
    ):
        for key in sorted(set().union(*records)):
            values = [record.get(key) for record in records]
            if any(item != values[0] for item in values[1:]):
                differences[f"{group}.{key}"] = values
    if differences:
        blocked.append("geometry_potentials_grid_or_incar_differ")
    if len({tuple(item["seed_mu_b"]) for item in rows if item.get("seed_mu_b")}) < 2:
        blocked.append("distinct_seeds_required")
    if not blocked:
        minimum = min(row["energy_sigma0_ev"] for row in rows)
        groups: dict[tuple[float, ...], int] = {}
        for row in rows:
            # Compare at the inclusive boundary without binary cancellation.
            delta = Decimal(str(row["energy_sigma0_ev"])) - Decimal(str(minimum))
            row["delta_energy_ev"] = float(delta)
            row["near_degenerate"] = delta <= Decimal(str(tolerance_ev))
            projection = tuple(row["final_projected_mu_b"])
            row["printed_projection_group"] = groups.setdefault(projection, len(groups) + 1)
    return {
        "status": "not_evaluated" if blocked else "compared",
        "blockers": sorted(set(blocked)),
        "scope": "static collinear runs, identical POSCAR/KPOINTS/POTCAR and settings except SYSTEM and MAGMOM",
        "near_degeneracy_ev": tolerance_ev,
        "indices_1based": list(indices),
        "order_basis": "MAGMOM vs all final site projections in POSCAR order at printed precision; "
                       "a zero cell integral does not imply zero local spin",
        "projection_vs_first_basis": "All final printed collinear site projections vs the first run's "
                                     "final table, not its seed. Numerical relations only, not proof of "
                                     "matching projection settings, magnetic states or wavefunctions.",
        "energy_basis": "sigma->0 eV per cell relative to the lowest printed energy; inclusive user tolerance",
        "ground_state": "not_evaluated",
        "wavefunction_stability": "not_evaluated",
        "sites_in_run_order": {
            str(i): {
                "seed_mu_b": [
                    row["seed_mu_b"][i - 1] if 0 < i <= len(row.get("seed_mu_b") or []) else None
                    for row in rows
                ],
                "final_projected_mu_b": [
                    (row.get("sites_mu_b") or {}).get(str(i)) if "reason" not in row else None for row in rows
                ],
            }
            for i in indices
        },
        "differences_in_run_order": differences,
        "attribution": "mixed_or_incomplete" if blocked else "fixed_geometry_seed_control",
        "runs": rows,
    }


def magnetic_candidate(name: str, values: list[float]) -> dict[str, Any]:
    return {
        "name": name,
        "requires_review": True,
        "moments_mu_b": values,
        "incar_overrides": {"ISPIN": 2, "MAGMOM": " ".join(f"{value:.8g}" for value in values)},
    }


def site_group_candidates(
    symbols: list[str], groups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Seed selected sites without identifying spin centres from the material name."""
    if not symbols or not isinstance(groups, list) or not 1 <= len(groups) <= 16:
        raise ValueError("require_structure_and_1_to_16_site_groups")
    base = [0.0] * len(symbols)
    for group in groups:
        magnitude = group["moment_mu_b"]
        if (type(magnitude) not in (int, float) or not math.isfinite(magnitude)
                or magnitude <= 0 or not group["indices"]):
            raise ValueError("require_positive_moment_and_site_indices")
        for index in group["indices"]:
            if type(index) is not int or not 0 <= index < len(base):
                raise ValueError("magnetic_site_out_of_range")
            if base[index] != 0:
                raise ValueError("magnetic_site_assigned_twice")
            if symbols[index] != group["symbol"]:
                raise ValueError("magnetic_site_element_mismatch")
            base[index] = float(magnitude)
    candidates = [magnetic_candidate("parallel", base)]
    # For two groups reversing either one differs only by global spin reversal.
    if len(groups) > 1:
        for number in range(1 if len(groups) == 2 else 0, len(groups)):
            values = base.copy()
            for index in groups[number]["indices"]:
                values[index] *= -1
            candidates.append(magnetic_candidate(f"reverse_group_{number}", values))
    return {
        "status": "candidate",
        "method": "site_groups.collinear.v1",
        "groups": groups,
        "index_base": 0,
        "unassigned_moment_mu_b": 0.0,
        "exhaustive": False,
        "candidates": candidates,
    }


def wyckoff_magnetic_candidates(
    structure_path: Path,
    group_moments: dict[str, float],
    *,
    symprec: float = 0.01,
) -> dict[str, Any]:
    """Group by element and Wyckoff letter and flip signs as in magmom_auto.py."""
    from pymatgen.io.vasp.inputs import Poscar
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    if not math.isfinite(symprec) or symprec <= 0:
        raise ValueError("symprec_must_be_positive")
    structure = Poscar.from_file(structure_path, check_for_potcar=False).structure
    dataset = SpacegroupAnalyzer(structure, symprec=symprec).get_symmetry_dataset()
    if dataset is None:
        raise ValueError("wyckoff_symmetry_dataset_unavailable")
    groups: dict[str, list[int]] = {}
    for index, (site, letter) in enumerate(zip(structure, dataset.wyckoffs, strict=True)):
        groups.setdefault(f"{site.species_string}_{letter}", []).append(index)
    unknown = sorted(set(group_moments) - groups.keys())
    if unknown or any(not math.isfinite(value) or value <= 0 for value in group_moments.values()):
        raise ValueError(f"invalid_magnetic_group_moments: unknown_groups={unknown}")

    participating = sorted(group_moments)
    base = [0.0] * len(structure)
    for group in participating:
        for index in groups[group]:
            base[index] = float(group_moments[group])
    candidates = [magnetic_candidate("FM_all", base)] if participating else []
    for count in (1, 2):
        if count >= len(participating):
            continue
        for reversed_groups in combinations(participating, count):
            values = base.copy()
            for group in reversed_groups:
                for index in groups[group]:
                    values[index] *= -1
            candidates.append(magnetic_candidate("AFM_" + "_".join(reversed_groups), values))
    for group in participating:
        if len(groups[group]) > 1:
            values = base.copy()
            for index in groups[group][1::2]:
                values[index] *= -1
            candidates.append(magnetic_candidate(f"AFM_internal_{group}", values))
    return {
        "status": "candidate" if candidates else "groups_detected",
        "method": "magmom_auto.wyckoff_collinear.v1",
        "symprec_angstrom": symprec,
        "groups": groups,
        "index_base": 0,
        "candidates": candidates,
    }


def read_collinear_site_moments(workdir: Path, *, observation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the final per-site OUTCAR magnetization with its ordered species."""
    from pymatgen.io.vasp.inputs import Poscar

    from chem_compute_vasp.calculation_analysis import (
        _check_relaxation_geometry,
        incar_values,
        outcar_method_setting_matches,
    )
    from chem_compute_vasp.magnetic_observation import magnetization_collector
    from chem_compute_vasp.parse import collected_structure_issues
    from chem_compute_vasp.text_output import stream_outcar_summary

    structure_path = next(
        (workdir / name for name in ("CONTCAR", "CONTCAR-", "POSCAR")
         if (workdir / name).is_file() and (workdir / name).stat().st_size),
        workdir / "POSCAR",
    )
    outcar_path = workdir / "OUTCAR"
    if observation is None and not outcar_path.is_file():
        outcar_path = workdir / "OUTCAR-"
    incar = workdir / "INCAR"
    conflicts: set[str] = set()
    settings = incar_values(incar.read_text(), conflicts=conflicts) if incar.is_file() else {}
    if conflicts.intersection({"ISPIN", "MAGMOM", "LSORBIT", "LNONCOLLINEAR"}) or any(
        key in settings and not outcar_method_setting_matches(key, value, settings[key])
        for key, value in (("ISPIN", "2"), ("LSORBIT", "F"), ("LNONCOLLINEAR", "F"))
    ):
        raise ValueError("collinear_site_moments_required")
    raw = structure_path.read_bytes()
    final = raw.decode("utf-8")
    structure = Poscar.from_str(final, read_velocities=False).structure
    if observation is None:
        consume, finish = magnetization_collector(collinear=True)
        observation = finish(stream_outcar_summary(
            outcar_path, poscar_path=structure_path, observe=consume, history_limit=1,
            capture_relaxation_step=True,
        ))
    observation = dict(observation)
    step = observation.pop("final_ionic_step", {})
    if len(observation["moments_mu_b"]) != len(structure):
        raise ValueError("complete_site_magnetization_table_required")
    symbols = [site.species_string for site in structure]
    executed = observation.pop("outcar_species", None)
    if executed is not None and executed != symbols:
        raise ValueError("magnetic_source_species_mismatch")
    # Atom counts do not establish site order. A final CONTCAR needs the
    # matching last force frame, including when identical species swap sites.
    original = final
    if structure_path.name != "POSCAR":
        source = workdir / "POSCAR"
        if source.is_file():
            original = source.read_text(encoding="utf-8")
            if collected_structure_issues(final, original):
                raise ValueError("magnetic_source_species_or_structure_mismatch")
        if not step.get("force_table_is_final"):
            raise ValueError("magnetic_source_final_frame_unavailable")
    geometry_check = "not_observed"
    if step:
        if not step.get("force_table_is_final") or _check_relaxation_geometry(
            dict(step), original, final, allow_cell_change=False,
        ):
            raise ValueError("magnetic_source_geometry_mismatch")
        geometry_check = "matched"
    initial = _collinear_seed(settings, len(structure))
    reported = observation.pop("reported_seeds", [])
    if initial and any(not outcar_method_setting_matches("MAGMOM", settings["MAGMOM"], v) for v in reported):
        raise ValueError("magnetic_source_seed_mismatch")
    return {
        "outcar": str(outcar_path),
        "structure": str(structure_path),
        "structure_sha256": hashlib.sha256(raw).hexdigest(),
        "geometry_check": geometry_check,
        "initial_magmom": initial or None,
        "seed_evidence": ("outcar_matched" if reported else "incar_only") if initial else "not_observed",
        "species": symbols,
        "species_check": "matched" if executed is not None else "not_observed",
        **observation,
        "index_base": 0,
    }


def inherit_collinear_moments(
    structure_path: Path,
    bulk_workdir: Path,
    bulk_site_map: list[int | None],
    *,
    scale: float = 1.2,
    unmapped_moments: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Propagate the supplied bulk-site correspondence in target POSCAR order."""
    from pymatgen.io.vasp.inputs import Poscar

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("magnetic_inheritance_scale_must_be_positive")
    structure = Poscar.from_file(structure_path, check_for_potcar=False).structure
    if len(bulk_site_map) != len(structure) or all(index is None for index in bulk_site_map):
        raise ValueError("bulk_site_map_requires_one_entry_per_target_atom_and_a_mapped_site")
    bulk = read_collinear_site_moments(bulk_workdir)
    defaults = unmapped_moments or {}
    moments = []
    for site, index in zip(structure, bulk_site_map, strict=True):
        element = site.species_string
        if index is None:
            value = defaults.get(element, 0.0)
        else:
            if not 0 <= index < len(bulk["species"]) or bulk["species"][index] != element:
                raise ValueError("bulk_site_map_species_or_index_mismatch")
            value = scale * bulk["moments_mu_b"][index]
        if not math.isfinite(value):
            raise ValueError("nonfinite_inherited_moment")
        moments.append(value)
    return {
        "status": "candidate",
        "method": "collinear_bulk_site_mapping.v1",
        "source_outcar": bulk["outcar"],
        "source_outcar_sha256": bulk["outcar_sha256"],
        "source_structure": bulk["structure"],
        "source_structure_sha256": bulk["structure_sha256"],
        "geometry_check": bulk["geometry_check"],
        "species_check": bulk["species_check"],
        "scale": scale,
        "index_base": 0,
        "bulk_site_map": bulk_site_map,
        "candidates": [magnetic_candidate("inherited_bulk", moments)],
    }


def propagate_bulk_afm_candidate(
    structure_path: Path,
    bulk_workdir: Path,
    anchors: dict[str, int],
    *,
    tolerance: float = 0.25,
    scale: float = 1.2,
    excluded_indices: Sequence[int] = (),
) -> dict[str, Any]:
    """Adapt analyze_afm_pairs and propagate_afm from zwyang's magmom_auto.py."""
    from pymatgen.io.vasp.inputs import Poscar

    if not math.isfinite(tolerance) or tolerance <= 0 or not math.isfinite(scale) or scale <= 0:
        raise ValueError("positive_finite_afm_tolerance_and_scale_required")
    target = Poscar.from_file(structure_path, check_for_potcar=False).structure
    state = read_collinear_site_moments(bulk_workdir)
    raw = Path(state["structure"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != state["structure_sha256"]:
        raise ValueError("magnetic_source_structure_changed")
    bulk = Poscar.from_str(raw.decode("utf-8"), read_velocities=False).structure
    reference_moments = state["moments_mu_b"]
    excluded = set(excluded_indices)
    if not anchors or any(index < 0 or index >= len(target) for index in excluded):
        raise ValueError("afm_anchors_and_valid_excluded_indices_required")
    diagnostics = {}
    moments = [0.0] * len(target)
    unresolved = False
    for element, anchor in anchors.items():
        indices = [
            i for i, site in enumerate(target) if site.species_string == element and i not in excluded
        ]
        if anchor not in indices:
            raise ValueError(f"invalid_afm_anchor:{element}")
        bulk_indices = [i for i, symbol in enumerate(state["species"]) if symbol == element]
        opposite_pairs = [
            bulk.get_distance(i, j)
            for i, j in combinations(bulk_indices, 2) if reference_moments[i] * reference_moments[j] < 0
        ]
        if not opposite_pairs:
            raise ValueError(f"bulk_opposite_sign_pair_required:{element}")
        distance = min(opposite_pairs)
        adjacent: dict[int, list[int]] = {i: [] for i in indices}
        for i, j in combinations(indices, 2):
            if abs(target.get_distance(i, j) - distance) < tolerance:
                adjacent[i].append(j)
                adjacent[j].append(i)
        signs = {anchor: 1}
        queue = deque([anchor])
        conflicts = set()
        while queue:
            i = queue.popleft()
            for j in adjacent[i]:
                expected = -signs[i]
                if j not in signs:
                    signs[j] = expected
                    queue.append(j)
                elif signs[j] != expected:
                    conflicts.add(tuple(sorted((i, j))))
        unassigned = sorted(set(indices) - signs.keys())
        magnitude = scale * max(abs(reference_moments[i]) for i in bulk_indices)
        if not math.isfinite(magnitude):
            raise ValueError(f"nonfinite_afm_moment:{element}")
        for i, sign in signs.items():
            moments[i] = sign * magnitude
        unresolved |= bool(conflicts or unassigned)
        diagnostics[element] = {
            "bulk_pair_distance_angstrom": float(distance),
            "anchor_index": anchor,
            "conflicting_pairs": [list(pair) for pair in sorted(conflicts)],
            "unassigned_indices": unassigned,
        }
    return {
        "status": "unresolved" if unresolved else "candidate",
        "method": "magmom_auto.distance_afm_collinear.v1",
        "source_outcar": state["outcar"],
        "source_outcar_sha256": state["outcar_sha256"],
        "source_structure": state["structure"],
        "source_structure_sha256": state["structure_sha256"],
        "geometry_check": state["geometry_check"],
        "species_check": state["species_check"],
        "index_base": 0,
        "elements": diagnostics,
        "candidates": [] if unresolved else [magnetic_candidate("distance_afm", moments)],
    }
