"""Bounded, read-only role hypotheses for unlabelled VASP adsorption archives."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from chem_compute_vasp.adsorption_method import adsorption_method_review
from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches
from chem_compute_vasp.electronic_descriptors import file_stamp, unchanged
from chem_compute_vasp.execution_settings import OutcarSettings, XmlSettings
from chem_compute_vasp.parse import VaspRealOutputDirectoryRequest, parse_vasp_real_output_directory

from servers.structure_poscar import _parse_poscar_bytes
from servers.vasp_adsorption_comparison import _clean_transfer, _endpoint, _geometry_groups, _source
from servers.vasp_campaign_paths import resolve_campaign_task_dirs


def _sites(pos, elements, *, ab_only=False):
    return [(s, tuple(round(x, 7) if ab_only and j == 2 else round(x % 1, 7) % 1
                      for j, x in enumerate(pos["fractional"][i])),
             tuple(pos["selective_flags"][i]) if pos["selective_dynamics"] else (True,) * 3)
            for i, s in enumerate(pos["atom_symbols"]) if s in elements]


def _same_cell(a, b):
    return all(abs(x - y) <= 2e-5 for u, v in zip(a, b, strict=True) for x, y in zip(u, v, strict=True))


def _inspect(path, row, budget, capture, stamps):
    files = {}
    remaining = 64_000_000
    for name in ("POSCAR", "CONTCAR", "OUTCAR", "vasprun.xml"):
        file = path / name
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"{name}_unavailable")
        stamp = file_stamp(file)
        stamps.append((file, stamp))
        size = stamp[2]
        if not 0 < size <= remaining or (name in ("POSCAR", "CONTCAR") and size > 8_000_000):
            raise ValueError(f"{name}_empty_or_oversize")
        if size > budget["remaining"]:
            raise ValueError("archive_read_limit")
        remaining -= size
        budget["remaining"] -= size
        with file.open("rb") as source:
            files[name] = source.read(size + 1)
        if len(files[name]) != size:
            raise ValueError("archive_changed")
    pos, end = (_parse_poscar_bytes(files[n], allow_velocity_block=True) for n in ("POSCAR", "CONTCAR"))
    if pos["atom_symbols"] != end["atom_symbols"]:
        raise ValueError("species_order_changed")
    pins = dict(task_id="inventory-" + sha256(str(path).encode()).hexdigest()[:16], output_directory=str(path),
                expected_atom_count=len(pos["atom_symbols"]), expected_poscar_sha256=pos["source_poscar_sha256"],
                expected_contcar_sha256=end["source_poscar_sha256"],
                expected_output_sha256={n: sha256(files[n]).hexdigest() for n in ("OUTCAR", "vasprun.xml")})
    # Use the clean-slab parser for every record to request the stricter static frame check.
    xml = XmlSettings()
    run = parse_vasp_real_output_directory(VaspRealOutputDirectoryRequest(run_label="clean_slab", **pins),
                                           contents=files, check_endpoint=True, method_out=xml)
    data = run.parsed_result.data
    row.update(_source(run), composition=Counter(pos["atom_symbols"]), review_input=pins,
               endpoint_frame=data["outcar_summary"]["endpoint_frame"], parser_blockers=data["parser_blockers"],
               settings=data["outcar_summary"]["adsorption_energy_settings"],
               poscar_constraints=data["force_summary"].get("poscar_constraints"))
    logs = OutcarSettings()
    if capture:
        logs.consume(files["OUTCAR"].decode(errors="replace"))
    return run, pos, end, files["POSCAR"], files["CONTCAR"], xml, logs


def _usable(row):
    return (row["energy_ev"] is not None and row["endpoint_frame"]["status"] == "matched"
            and row["geometry_evidence"] != "unverified"
            and not set(row["parser_blockers"]) - {"authorized_execution_evidence_required"})


def _method(records, covered, clean, gas):
    runs = {"slab_adsorbate": records[covered][0], "clean_slab": records[clean][0]}
    if gas is not None:
        runs["isolated_adsorbate"] = records[gas][0]
    method = adsorption_method_review(runs)
    missing = []
    for role, run in method["runs"].items():
        keys = ["cutoff_ev"] if role == "isolated_adsorbate" else ["cutoff_ev", "mesh", "offsets"]
        missing.extend(f"{role}:{k}" for k in keys if run["energy_settings"].get(k) is None)
        if "GGA" not in run["parameters"]:
            missing.append(f"{role}:GGA")
    return dict(blockers=method["blockers"], unknown=missing)


def _screen(rows, records, a, b, extra):
    case = dict(covered=a, relaxed_clean=b, excess=dict(extra), status="needs_review", reasons=[],
                isolated_candidates=[i for i in records if rows[i]["composition"] == extra], static_checks=[])
    reasons = case["reasons"]
    slab = rows[b]["composition"]
    if slab.keys() & extra.keys():
        reasons.append("shared_species_need_explicit_partition")
    initial, final = records[b][1:3]
    start = records[a][1]
    case["substrate_matches"] = [
        name for name, ref in (("POSCAR", initial), ("CONTCAR", final))
        if _same_cell(start["lattice"], ref["lattice"]) and _sites(start, slab) == _sites(ref, slab)
    ]
    if not case["substrate_matches"]:
        reasons.append("ordered_substrate_sites_or_masks_unresolved")
    if not _usable(rows[a]) or not _usable(rows[b]):
        reasons.append("covered_or_relaxed_frame_unverified")
    if reasons:
        return case
    gas = None
    if not case["isolated_candidates"]:
        reasons.append("isolated_missing")
    elif len(case["isolated_candidates"]) > 1:
        reasons.append("multiple_isolated_candidates")
    elif not _usable(rows[case["isolated_candidates"][0]]):
        reasons.append("isolated_frame_unverified")
    else:
        gas = case["isolated_candidates"][0]
    # A missing molecule does not prevent an independent check of the two slabs.
    slab_issues = []
    source = case["relaxation_energy_review"] = _method(records, a, b, gas)
    matching = []
    for i in records:
        if rows[i]["composition"] != slab:
            continue
        if rows[i]["geometry_evidence"] == "unverified":
            slab_issues.append("unknown_clean_record_mode")
        if rows[i]["geometry_evidence"] != "static":
            continue
        method = _method(records, a, i, gas)
        link = _clean_transfer({"clean_relaxation": rows[b], "clean_slab": rows[i]}, method,
                               structures=(records[b][4], records[i][3]))
        case["static_checks"].append(dict(index=i, geometry=link["status"], conflicts=link["conflicts"],
                                          unresolved=link["unresolved"], **method))
        if link["status"] == "matched" and not method["blockers"] and not method["unknown"] and _usable(rows[i]):
            matching.append(i)
        elif link["status"] == "unverified" or (link["status"] == "matched" and method["unknown"]):
            slab_issues.append("static_evidence_incomplete")
    if matching and not source["blockers"]:
        slab_issues.append("check_relaxed_vs_static_energy_protocol")
    if len(matching) > 1:
        slab_issues.append("multiple_static_candidates")
    if slab_issues:
        reasons.extend(slab_issues)
        return case
    roles = dict(slab_adsorbate=a)
    if gas is not None:
        roles["isolated_adsorbate"] = gas
    if matching:
        roles.update(clean_slab=matching[0], clean_relaxation=b)
        case["status"] = "static_candidate"
    else:
        roles.update(clean_slab=b)
        if not source["blockers"] and not source["unknown"]:
            case["status"] = "relaxed_candidate"
        elif (source["blockers"] == ["adsorption_method_mismatch:ENCUT"] and not source["unknown"]
              and gas is not None and rows[a]["settings"]["cutoff_ev"] == rows[gas]["settings"]["cutoff_ev"]):
            case["status"] = "check_one_clean_static"
            case["target_if_confirmed"] = {k: rows[a]["settings"][k] for k in ("cutoff_ev", "mesh", "offsets")}
        elif gas is not None:
            reasons.append("review_method_or_sampling")
    handoff = case["partial_review_arguments" if gas is None else "review_arguments"] = dict(
        task_id=f"archive-{a}-{b}", reference_review_only=True,
        **{role: dict(rows[i]["review_input"], run_label="clean_slab" if role == "clean_relaxation" else role)
           for role, i in roles.items()},
    )
    if matching:
        handoff["clean_slab"]["expected_relaxation_sha256"] = {
            "POSCAR": rows[b]["poscar_sha256"], "CONTCAR": rows[b]["contcar_sha256"], **rows[b]["output_sha256"],
        }
    return case


def _repeat_settings(indices, records):
    """Compare the covered outputs to each other, not to their proposed references."""
    method = adsorption_method_review({str(i): records[i][0] for i in indices}, covered_group=True)
    missing = {}
    observed = {}
    differences = []
    for i in indices:
        evidence = method["runs"][str(i)]
        xml = records[i][5]
        settings = evidence["energy_settings"]
        absent = [key for key in ("mesh", "offsets", "cutoff_ev") if settings[key] is None]
        if "GGA" not in evidence["parameters"]:
            absent.append("GGA")
        tags = observed[str(i)] = {}
        for tag in ("ISPIN", "ISMEAR", "SIGMA", "NELECT", "IVDW", "LSORBIT", "LNONCOLLINEAR", "LDIPOL", "IDIPOL"):
            value = xml.values["parameters"].get(tag, "")
            if (value.upper() in {"", "--", "?", "UNKNOWN", "N/A"} or len(value) > 48
                    or any(not outcar_method_setting_matches(tag, value, v)
                           for v in xml.prior["parameters"].get(tag, []))):
                absent.append(tag)
                continue
            tags[tag] = value
        missing[str(i)] = absent
    for tag in sorted(set().union(*observed.values())):
        values = {i: r[tag] for i, r in observed.items() if tag in r}
        first = next(iter(values.values()))
        if any(not outcar_method_setting_matches(tag, first, v) for v in values.values()):
            differences.append(dict(tag=tag, values=values))
    return dict(
        indices=indices, method_conflicts=method["conflicts"], method_blockers=method["blockers"],
        xml_parameter_differences=differences, missing_or_ambiguous=missing,
        scope="Record numbers, not site labels. Covered runs only. See records for source hashes, settings "
              "and POSCAR constraints. Missing is not agreement. Differences warrant review, not proof of "
              "the cause of an energy spread. Check PAW identity, final spin states and convergence separately.",
    )


def _archive_endpoints(arguments, rows, records, cases, stamps):
    """Only carry an unambiguous ordered input partition into geometry review."""
    check = arguments.get("endpoint_check")
    frames, partitions, candidates = {}, {}, {}
    for case in cases:
        a, b = case["covered"], case["relaxed_clean"]
        # A gas reference may expose a method mismatch. This changes energy
        # eligibility, never the mapping of the two measured slab geometries.
        if (set(case["reasons"]) - {"isolated_missing", "multiple_isolated_candidates",
                                    "isolated_frame_unverified", "review_method_or_sampling"}
                or rows[a]["geometry_evidence"] != "ionic_converged"):
            continue
        slab = rows[b]["composition"]
        start = records[a][1]
        # The inventory also admits bulk-equivalent images. Do not wrap c
        # when carrying the match into the a/b surface contact check.
        matches = [name for name, ref in zip(("POSCAR", "CONTCAR"), records[b][1:3], strict=True)
                   if name in case["substrate_matches"]
                   and _sites(start, slab, ab_only=True) == _sites(ref, slab, ab_only=True)]
        if not matches:
            continue
        indices = [i for i, symbol in enumerate(start["atom_symbols"], 1) if symbol in slab]
        candidate = dict(substrate_indices_1based=indices, relaxed_clean=b, matched_clean_files=matches,
                         covered_poscar_sha256=rows[a]["poscar_sha256"],
                         covered_contcar_sha256=rows[a]["contcar_sha256"])
        candidates[a] = candidate
        if check:
            partitions[a] = b, tuple(sorted(case["excess"].items()))
            candidate["final_site"] = _endpoint(
                dict(rows[a], substrate_indices_1based=indices), rows[a]["review_input"], check,
                arguments["periodic_boundary_flags"], frames, partition_source="ordered_archive_substrate_match",
            )
    summary = dict(
        candidate_indices=sorted(candidates),
        scope="One-based records. Conditional a/b surface partitions by ordered initial sites, masks and "
              "disjoint elements. Not a builder label, proof of atom order, degeneracy or energetic ranking. "
              "Confirm same_order, periodic axes and contact ranges before checking endpoints.",
    )
    if check and "symprec_A" in check:
        # Keep original inventory indices, including gaps for non-covered runs.
        mapped = [dict(row, **candidates.get(i, {})) for i, row in rows.items()]
        summary["geometry_equivalence"] = _geometry_groups(
            mapped, frames, check["symprec_A"], archive_partitions=partitions,
        )
        summary["repeat_settings"] = [_repeat_settings(group, records)
                                      for group in summary["geometry_equivalence"]["groups"] if len(group) > 1]
    try:
        unchanged(stamps)
    except (ValueError, OSError):
        return dict(candidate_indices=[], reason="archive_changed_during_review")
    for i, candidate in candidates.items():
        rows[i]["endpoint_candidate"] = candidate
    return summary


def review_archive(arguments, *, preview_source=None):
    root = Path(arguments["clean_search_root"]).expanduser()
    if not arguments["clean_search_root"].strip() or root.is_symlink() or not root.is_dir():
        raise ValueError("invalid_search_root")
    paths = resolve_campaign_task_dirs({"project_root": str(root)})
    rows, records, cases = {}, {}, []
    stamps = []
    budget = {"remaining": 192_000_000}
    truncated = len(paths) > 24
    for i, path in enumerate(paths[:24], 1):
        row = rows[i] = dict(index=i, output_directory=str(path))
        try:
            records[i] = _inspect(path, row, budget, preview_source is not None, stamps)
        except (ValueError, OSError, IndexError, KeyError, RuntimeError, ArithmeticError) as exc:
            row["unavailable"] = str(exc)
    for a in records:
        for b in records:
            if (rows[b]["geometry_evidence"] != "ionic_converged"
                    or not rows[b]["composition"] < rows[a]["composition"]
                    or not _same_cell(records[a][2]["lattice"], records[b][2]["lattice"])):
                continue
            if len(cases) == 24:
                truncated = True
                break
            cases.append(_screen(rows, records, a, b, rows[a]["composition"] - rows[b]["composition"]))
    # Same-cell subsets alone are not competing ordered substrate matches. Keep
    # nonmatches visible, without suppressing an independent candidate's review.
    counts = Counter(c["covered"] for c in cases if c["substrate_matches"])
    for case in cases:
        if case["substrate_matches"] and counts[case["covered"]] > 1:
            case["reasons"].append("multiple_relaxed_parents")
            case.pop("partial_review_arguments", None)
        if truncated or len(paths) != len(records):
            case["reasons"].append("inventory_incomplete")
            if (case["status"] in ("static_candidate", "relaxed_candidate") and "review_arguments" in case
                    and counts[case["covered"]] == 1):
                case["partial_review_arguments"] = {
                    k: v for k, v in case["review_arguments"].items() if k != "isolated_adsorbate"
                }
        if case["reasons"]:
            case["status"] = "needs_review"
            case.pop("target_if_confirmed", None)
            case.pop("review_arguments", None)
        elif case["status"] == "check_one_clean_static":
            pins = {k: v for k, v in case["review_arguments"].items() if isinstance(v, dict)}
            digest = sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
            case["static_preview"] = dict(
                tool="vasp_input_bundle_compile",
                arguments=dict(task_family="static", write=False, defer_potcar=True,
                               clean_static_source=dict(clean_search_root=str(root.resolve()), group_sha256=digest)),
                next_check="Supply a preview workdir and declared periodic_boundary_flags; inspect unresolved choices.",
            )
            if preview_source is not None and digest == preview_source["group_sha256"]:
                preview_source.update(pins=pins, covered=records[case["covered"]], clean=records[case["relaxed_clean"]],
                                      isolated=records[case["isolated_candidates"][0]])
    endpoints = _archive_endpoints(arguments, rows, records, cases, stamps)
    return dict(
        status="review", task_id=arguments["task_id"], tool="vasp_real_adsorption_qualify",
        reference_review_only=True, discovered=len(paths), truncated=truncated, records=list(rows.values()),
        unresolved=[] if cases else ["no_same_cell_relaxed_subset_check_roles_and_frames"],
        endpoint_summary=endpoints,
        hypotheses=cases, adsorption_energy_ev=None, publication_ready=False, can_promote_to_success=False,
        can_promote_to_claim_evidence=False,
        scope="Depth 5, first 24 directories and 24 pairs, 64 MB/run, 192 MB total. Same-cell relaxed substrate "
              "and one separate isolated cell by excess composition only. Check ordered initial sites and masks; "
              "no atom remapping. No match does not mean absent. No assignment, energy subtraction or submission.",
        next_check="Confirm roles, isolated species, stoichiometry, spin, potentials, common method and receipts "
                   "before reusing review_arguments. partial_review_arguments checks the slabs only, "
                   "not uniqueness or reference validity. Only if confirmed and no other archive matches, "
                   "check_one_clean_static suggests one static from the relaxed clean CONTCAR at covered settings. "
                   "If no unique hypothesis, supply explicit directories and substrate_indices_1based.",
    )
