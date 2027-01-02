"""Read-only comparison of covered cells against one collected pair of references."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from fractions import Fraction
from io import StringIO
from itertools import pairwise
from pathlib import Path

from chem_compute_vasp.analyze import (
    VaspRealAdsorptionAnalysisRequest,
    analyze_vasp_real_adsorption_outputs,
)
from chem_compute_vasp.parse import (
    VaspRealOutputDirectoryRequest,
    VaspRealOutputPackage,
    parse_vasp_real_output_directory,
)
from chem_mcp_shared import JsonDict


def _source(run: VaspRealOutputPackage) -> JsonDict:
    data = run.parsed_result.data
    structure = data["contcar_summary"]
    static = data["outcar_summary"].get("static_observation", {})
    mode = "unverified"
    if static.get("mode_verified"):
        mode = "static"
    elif data["convergence_summary"]["ionic_converged"]:
        mode = "ionic_converged"
    return {
        "geometry_evidence": mode,
        "species": structure["species"],
        "counts": structure["counts"],
        "task_id": run.task_id,
        "output_directory": run.output_directory,
        "execution_evidence_ref": run.provenance_event.metadata.get("execution_evidence_ref"),
        **data["structure_hashes"],
        "energy_source": data["energy_summary"]["selected_energy_source"],
        "energy_ev": data["energy_summary"]["selected_total_energy_ev"],
        "output_sha256": {
            k: v["sha256"]
            for k, v in data["file_manifest"].items()
            if k in {"OUTCAR", "vasprun.xml"}
        },
    }


def _reference_pair_id(references: JsonDict) -> str:
    """A short lookup key for detached plots. Independent of folder names."""
    identity = {
        key: references[key] for key in ("reference_state_ref", "method_profile_ref", "periodic_boundary_flags")
    }
    for role in ("clean_slab", "isolated_adsorbate"):
        identity[role] = {
            key: references[role].get(key) for key in ("contcar_sha256", "output_sha256")
        }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]


def _reference_formula(run: JsonDict) -> str:
    counts: Counter[str] = Counter()
    for symbol, count in zip(run["species"], run["counts"], strict=True):
        if not re.fullmatch("[A-Z][a-z]?", symbol):
            return "?"
        counts[symbol] += count
    formula = "".join(symbol + (str(n) if n > 1 else "") for symbol, n in counts.items() if n)
    return formula if 0 < len(formula) <= 12 else "see CSV"


def _initial_site(row: JsonDict, item: JsonDict, *, components: bool = False) -> JsonDict:
    """Bind only the submitted POSCAR; this is not a relaxed occupation check."""
    from servers.vasp_force_identity import candidate_rows

    directory = Path(row["output_directory"])
    manifest = directory / item["candidate_manifest_path"]
    path = directory / "POSCAR"
    unverified = {"status": "unverified", "candidate_manifest_path": str(manifest)}
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8_000_000:
            return dict(unverified, reason="initial_poscar_unavailable")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != row["poscar_sha256"] or digest != item.get("expected_poscar_sha256", "").lower():
            return dict(unverified, reason="initial_poscar_hash_unverified")
        site: JsonDict = {}
        checksum, rows, directed = candidate_rows(manifest, content, site=site)
        if components:
            site["component_sources"] = sorted({
                (r["role"], r["source_sha256"], r.get("source_record_sha256", "")) for r in rows
            })
            site["substrate_indices_1based"] = [r["poscar_index"] + 1 for r in rows if r["role"] == "substrate"]
        if directed:
            site["slab_atoms_1based"] = [
                rows[i]["source_atom_index"] + 1 for i in directed["substrate_indices"]
            ]
        return dict(
            site, status="matched_input", candidate_manifest_path=str(manifest),
            poscar_sha256=digest, atom_identity_map_sha256=checksum,
            scope="original_builder_site_not_final_occupation",
        )
    except (OSError, ValueError, ArithmeticError, KeyError, IndexError, TypeError, AttributeError, RuntimeError):
        return dict(unverified, reason="candidate_manifest_or_mapping_unverified")


def _endpoint(
    row: JsonDict, item: JsonDict, check: JsonDict, flags: list[bool], frames: dict[int, JsonDict],
    *, partition_source: str = "declared_substrate_rows",
) -> JsonDict:
    """Reuse the mapped geometry review. Never inherit a site from the initial task label."""
    from chem_compute_vasp.electronic_descriptors import digest_at, file_stamp

    from servers.structure_adsorption_checks import structure_adsorption_preflight

    site = row.get("initial_site", {})
    unknown = {"assessment": "unverified"}
    declared = row.get("substrate_indices_1based") if "candidate_manifest_path" not in item else None
    if not declared and site.get("status") != "matched_input":
        return dict(unknown, reason="initial_site_unverified")
    if flags != [True, True, False] or check.get("same_order") is not True:
        return dict(unknown, reason="requires_ab_surface_and_declared_same_order")
    directory = Path(row["output_directory"])
    end = directory / "CONTCAR"
    if not row.get("contcar_sha256") or row["contcar_sha256"] != item.get("expected_contcar_sha256", "").lower():
        return dict(unknown, reason="final_hash_unverified")
    try:
        if end.is_symlink() or not end.is_file() or end.stat().st_size > 8_000_000:
            return dict(unknown, reason="final_structure_unavailable")
        start = directory / "POSCAR"
        indices = list(range(sum(row["counts"])))
        if declared:
            # An explicit partition of two bound files is not a builder receipt.
            # Never fall back to it when a requested manifest failed to bind.
            if (not row.get("poscar_sha256") or row["poscar_sha256"] != item.get("expected_poscar_sha256", "").lower()
                    or start.is_symlink() or not start.is_file() or start.stat().st_size > 8_000_000):
                return dict(unknown, reason="initial_poscar_hash_unverified")
            slab = {i - 1 for i in declared}
            source = dict(slab_indices=sorted(slab), adsorbate_indices=[i for i in indices if i not in slab])
        else:
            manifest = Path(site["candidate_manifest_path"])
            stamp = file_stamp(manifest)
            if digest_at(manifest, stamp) != site["candidate_manifest_sha256"]:
                return dict(unknown, reason="candidate_manifest_changed")
            source = dict(candidate_manifest_path=str(manifest))
        review = structure_adsorption_preflight(dict(
            **source, structure_path=str(end),
            reference=dict(path=str(start), target_indices=indices),
            adsorption=dict(ranges=check["ranges"]),
        ))
        identity = review.get("endpoint_identity", {})
        if ((not declared and file_stamp(manifest) != stamp)
                or identity.get("source_poscar_sha256") != row["contcar_sha256"]
                or identity.get("reference_sha256") != row["poscar_sha256"]
                or (not declared and review.get("atom_identity_map_sha256") != site["atom_identity_map_sha256"])):
            return dict(unknown, reason="endpoint_binding_unverified", problems=review["problems"])
        detail = review["adsorption"]
        comparison = review.get("reference_comparison", {})
        contacts = detail["contacts"]
        if review.get("reference_mapping_review"):
            assessment = "ambiguous_mapping"
        elif (review["problems"] or identity["geometry_blockers"] or detail["incomplete"]
              or detail["short"] or detail["unknown_pairs"]):
            assessment = "unresolved"
        elif comparison.get("endpoint_has_more_fragments"):
            assessment = "possible_dissociation"
        elif identity["original_species_status"] != "declared_checks_passed":
            assessment = "species_review"
        elif comparison.get("endpoint_contact_state") == "no_contact":
            assessment = "no_contact"
        elif detail["denticity"] == 1 and detail["components"] == 1:
            assessment = {1: "top_like", 2: "bridge_like"}.get(len(contacts), "coordination_review")
        else:
            assessment = "coordination_review"
        frame = row["endpoint_frame"]
        verified = frame["status"] == "matched"
        if (verified and "symprec_A" in check and assessment in {"top_like", "bridge_like", "coordination_review"}
                and contacts and identity["original_species_status"] == "declared_checks_passed"):
            frames[row["index"]] = review
        contact = dict(
            assessment=assessment, endpoint_identity=identity, index_base=0,
            mapping_source=partition_source if declared else "builder_manifest",
            contacts=contacts, initial_contacts=comparison.get("initial", {}).get("contacts"),
            initial_contact_metrics=comparison.get("initial", {}).get("contact_metrics"),
            denticity=detail["denticity"], contact_metrics=detail["contact_metrics"],
            ranges=check["ranges"], radius_source=detail["radius_source"],
            problems=review["problems"], review_reasons=review["review_reasons"],
            scope="Declared same order. Contact topology in CONTCAR only, not proof of a site, "
                  "chemical state, trajectory or desorption.",
        )
        if not verified:
            return dict(unknown, reason=frame.get("reason", "static_not_relaxed"), contcar_only=contact)
        return contact
    except (OSError, ValueError, KeyError, ArithmeticError, TypeError, IndexError, RuntimeError, ImportError):
        return dict(unknown, reason="endpoint_review_unavailable")


def _label_review(row: JsonDict) -> bool:
    final = row.get("final_site", {})
    initial = row.get("initial_site", {}).get("type")
    # A preserved contact graph cannot confirm a builder site that disagreed
    # with the measured coordination from the beginning.
    return (final.get("endpoint_identity", {}).get("retain_original_label") is not True
            or initial not in {"top", "bridge"} or final.get("assessment") != f"{initial}_like")


def _group_energy_review(rows: list[JsonDict], group: list[int]) -> JsonDict:
    """Locate differing observations without treating a duplicate as a lower-energy site."""
    records = []
    for i in group:
        row = rows[i - 1]
        frame = row["endpoint_frame"]
        records.append(dict(
            index=i, task_id=row["task_id"], energy_ev=row["energy_ev"], energy_source=row["energy_source"],
            force_table_1based=frame["force_table_1based"], energy_alignment=frame["energy_alignment"],
            blockers=row["blockers"], site_series_blockers=row.get("site_series_blockers", []),
        ))
    values = [r["energy_ev"] for r in records if r["energy_ev"] is not None]
    issues = [r["index"] for r in records if r["energy_alignment"]["blockers"]]
    result = dict(
        indices=group, records=records, unresolved_energy_indices=issues,
        scope="Raw electronic free energies in eV per covered cell, not adsorption energies, uncertainty "
              "or a site ranking. No agreement threshold or preferred record.",
        next_check="Check terminal step, hashes and convergence first. Compare Hamiltonian, potentials, sampling, "
                   "smearing, spin state and constraints before interpreting differences. Do not select by energy.",
    )
    if not issues and len(values) == len(group) and math.isfinite(span := max(values) - min(values)):
        result["raw_range_ev_per_cell"] = span
    return result


def _geometry_groups(
    rows: list[JsonDict], frames: dict[int, JsonDict], tolerance: float, *, archive_partitions: dict | None = None,
) -> JsonDict:
    """Compare checked end structures, not initial site names, contacts or energy tolerances."""
    from servers.structure_adsorption_checks import _batch_equivalence

    policy = dict(symprec_A=tolerance, proper_rotations_only=True, preserve_adsorbate_order=True)
    groups = []
    skipped = []
    partitions = defaultdict(list)
    alignments = []
    for row in rows:
        index = row["index"]
        if archive_partitions is not None and index not in archive_partitions:
            continue
        if index not in frames:
            skipped.append(dict(index=index, reason=row.get("final_site", {}).get("assessment", "unverified")))
            continue
        key = (archive_partitions[index] if archive_partitions is not None
               else (row["isolated_reference_units"], row["adsorbed_faces"]))
        partitions[key].append(index)
    for indices in partitions.values():
        # Use a stable representative order even if the original request is reversed.
        indices.sort(key=lambda i: frames[i]["source_poscar_sha256"])
        try:
            result = _batch_equivalence([frames[i] for i in indices], policy, align_slab_origins=True)
            for entry in result["slab_alignments"]:
                alignments.append(dict(entry, index=indices[entry["index"]],
                                       origin_index=indices[entry["origin_index"]]))
        except (ImportError, ValueError, RuntimeError, ArithmeticError, OSError):
            skipped.extend(dict(index=i, reason="symmetry_review_unavailable") for i in indices)
            continue
        for entry in result["skipped"]:
            skipped.append(dict(index=indices[entry["index"]], reason=entry["reason"]))
        for members in result["groups"]:
            group = sorted(indices[i] for i in members)
            groups.append(group)
            for i in group:
                rows[i-1]["final_site"]["geometry_group_indices"] = group
    return dict(
        **policy, groups=sorted(groups), skipped=sorted(skipped, key=lambda e: e["index"]),
        slab_alignments=alignments,
        **({"energy_reviews": [_group_energy_review(rows, g) for g in sorted(groups) if len(g) > 1]}
           if archive_partitions is None else {}),
        status="not_evaluated" if not groups else "partial" if skipped else "ok",
        scope="One-based rows. Candidate matches to a representative within compatible cell, mask, "
              "source and atom-order partitions. Subtract only a common rigid displacement of all ordered "
              "slab rows modulo a,b on scratch geometries. origin_index identifies a slab origin, not a site. "
              "Not an independent-site count or physical degeneracy. " + (
              "Review energy discrepancies within groups; no task removed or energy averaged."
              if archive_partitions is None else "Geometry only within a common relaxed parent and excess composition."),
    )


def _endpoint_summary(
    rows: list[JsonDict], frames: dict[int, JsonDict], check: JsonDict, *, configuration_only: bool = False,
) -> JsonDict:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        groups[row.get("final_site", {}).get("assessment", "unverified")].append(row["index"])
    return dict(
        by_final_contacts=dict(groups),
        **({"geometry_equivalence": _geometry_groups(rows, frames, check["symprec_A"])}
           if "symprec_A" in check else {}),
        original_label_review_indices=[r["index"] for r in rows if _label_review(r)],
        raw_energy_indices=[r["index"] for r in rows if r.get("energy_ev") is not None],
        **({} if configuration_only else {
            "energy_review_indices": [r["index"] for r in rows if r["status"] == "review"],
        }),
        scope="One-based rows: raw_energy_indices have covered-cell energy_ev. "
              "Energy does not establish the original site label. Matching contact types do not "
              "establish identical structures." + ("" if configuration_only else
              " energy_review_indices have an adsorption difference for review."),
        **({"next_check": "Review endpoint_frame and recover the matching CONTCAR and completed force table. "
                          "Without a verified builder map, use structure_adsorption_preflight on CONTCAR "
            "with explicit adsorbate_indices, slab_indices and adsorption.ranges for contacts only. "
            "Do not infer initial identity from the final geometry."} if "unverified" in groups else {}),
    )


def _increments(rows: list[JsonDict], references: JsonDict, runs: dict[int, VaspRealOutputPackage],
                isolated: VaspRealOutputPackage) -> None:
    """Compare specified endpoints, never a lower envelope or a gap divided by N."""
    from chem_compute_vasp.adsorption_method import adsorption_method_review, surface_review

    for row in rows:
        if row["status"] != "review":
            continue
        n = row["isolated_reference_units"]
        step = row["increment"] = dict(from_units=n - 1, to_units=n, status="unavailable")
        previous = references["clean_slab"]
        if n > 1:
            lower = [r for r in rows if r["isolated_reference_units"] == n - 1]
            matches = [r for r in lower if r["adsorbed_faces"] == row["adsorbed_faces"]]
            usable = [r for r in matches if r["status"] == "review"]
            if len(usable) != 1:
                step["candidate_indices"] = [r["index"] for r in lower]
                if not lower:
                    step["reason"] = "missing_previous_coverage"
                elif not matches:
                    step["reason"] = "no_matching_face_count"
                else:
                    step["reason"] = "ambiguous_previous_coverage" if usable else "excluded_previous_coverage"
                continue
            previous = usable[0]
            step["from_index"] = previous["index"]
            # Shared references may lack XML tags that contradict each other
            # in the two covered runs. Compare those outputs directly as well.
            a, b = runs[previous["index"]], runs[row["index"]]
            method = adsorption_method_review(dict(previous=a, current=b), covered_group=True)
            surface = surface_review(dict(clean_slab=a, slab_adsorbate=b, isolated_adsorbate=isolated))
            if method["blockers"] or surface["blockers"]:
                step.update(reason="incompatible_adjacent_runs", method_conflicts=method["conflicts"],
                            surface_conflicts=surface["blockers"])
                continue
        step.update(from_task_id=previous["task_id"], from_energy_ev=previous["energy_ev"])
        value = row["energy_ev"] - previous["energy_ev"] - references["isolated_adsorbate"]["energy_ev"]
        if math.isfinite(value):
            step["status"] = "review"
            row["incremental_adsorption_energy_ev"] = value
        else:
            step["reason"] = "non_finite_increment"


def _site_interpretation(summary: JsonDict, rows: list[JsonDict], frames: dict[int, JsonDict]) -> str:
    """Interpret geometry separately from the numeric covered-cell difference."""
    if not summary:
        return "Energy only. Initial labels are not final sites. With builder maps, request endpoint_check."
    contacts = summary["by_final_contacts"]
    if "no_contact" in contacts or "possible_dissociation" in contacts:
        return "Not two verified adsorbed endpoints. Check contact loss or fragmentation; not proof of desorption."
    if set(contacts) - {"top_like", "bridge_like", "coordination_review"}:
        return "Endpoint identity unresolved. Do not rank sites by the covered-cell difference."
    geometry = summary.get("geometry_equivalence")
    if not geometry:
        return "Contact review only. Supply endpoint_check.symprec_A to check for duplicate final structures."
    if geometry["groups"] == [[1, 2]]:
        return "Candidate same final geometry. Audit any energy mismatch, not a difference between two sites."
    if geometry["groups"] == [[1], [2]]:
        # Singleton groups can also come from independent source partitions.
        # Within a partition identical final digests are always grouped before
        # symmetry matching, so two such singletons were never compared.
        first, second = frames[1], frames[2]
        same_bytes = first["source_poscar_sha256"] == second["source_poscar_sha256"]
        changed_source = any(
            first.get(section, {}).get(field) != second.get(section, {}).get(field)
            for section, field in (("mapped_adsorbate", "record_sha256"), ("directed_site", "bare_sha256"))
        )
        if same_bytes or changed_source or any(
            rows[0][field] != rows[1][field] for field in ("isolated_reference_units", "adsorbed_faces")
        ):
            clue = "Identical CONTCAR bytes are a clue only. " if same_bytes else ""
            return (clue + "Separate input partitions; no cross-partition geometry comparison. "
                    "Review sources and atom mappings before counting distinct sites or comparing energies.")
        return ("No shared geometry group within compatible input partitions at the declared tolerance. "
                "Compare final configurations only, not necessarily distinct sites.")
    return "Endpoint equivalence unresolved. Do not infer two independent sites."


def _slab_basis(directory: Path, indices: list[int] | None = None) -> JsonDict:
    """Screen initial sites without assigning relaxed atoms by index or proximity."""
    from chem_compute_vasp.text_output import stream_vasprun_summary

    from servers.structure_poscar import _parse_poscar_bytes

    def structure(name):
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8_000_000:
            raise ValueError(f"{name}_unavailable")
        return _parse_poscar_bytes(path.read_bytes(), allow_velocity_block=True)

    pos = structure("POSCAR")
    end = structure("CONTCAR")
    if pos["atom_symbols"] != end["atom_symbols"]:
        raise ValueError("species_order_changed")
    rows = range(len(pos["atom_symbols"])) if indices is None else [i - 1 for i in indices]
    sites, masks = [], []
    for i in rows:
        symbol = pos["atom_symbols"][i]
        sites.append((symbol, *(round(x % 1, 7) % 1 for x in pos["fractional"][i])))
        flags = pos["selective_flags"][i] if pos["selective_dynamics"] else [True] * 3
        masks.append((symbol, "".join("T" if value else "F" for value in flags)))
    xml = directory / "vasprun.xml"
    summary = {}
    if not xml.is_symlink() and xml.is_file() and xml.stat().st_size <= 64_000_000:
        summary = stream_vasprun_summary(xml)
    return dict(
        poscar_sha256=pos["source_poscar_sha256"], contcar_sha256=end["source_poscar_sha256"],
        xml_sha256=summary.get("source_sha256"), grid=summary.get("kpoints_generation") or {},
        xml_steps=summary.get("calculation_count", 0),
        input_cell=pos["lattice"], final_cell=end["lattice"],
        composition=dict(Counter(x[0] for x in sites)), freedoms=dict(Counter(":".join(x) for x in masks)),
        sites_sha256=hashlib.sha256(repr(sorted(sites)).encode()).hexdigest(),
        masks_at_sites_sha256=hashlib.sha256(repr(sorted(zip(sites, masks, strict=True))).encode()).hexdigest(),
    )


def _clean_candidates(root: str, covered: JsonDict, partition: JsonDict) -> JsonDict:
    from chem_compute_vasp.electronic_descriptors import digest_at, file_stamp

    from servers.vasp_campaign_paths import resolve_campaign_task_dirs

    scan = dict(status="unverified", rows=[], max_depth=5, inspection_limit=24,
                scope="Campaign folders only, depth 0-5. Screening only: compare unordered POSCAR substrate "
                      "sites (7 decimal fractional coordinates modulo cell), Direct freedoms, input and final "
                      "cells (Å), XML mesh/centering/shift. Not method, convergence or endpoint validation. "
                      "Inspect compatible records before assigning any reference. No energy ranking.")
    if partition["status"] != "declared_rows_only":
        return dict(scan, reason="covered_partition_unverified")
    source = Path(covered["output_directory"]).resolve()
    try:
        base = Path(root).expanduser()
        if not root.strip() or base.is_symlink() or not base.is_dir():
            return dict(scan, reason="invalid_search_root")
        dirs = [p for p in resolve_campaign_task_dirs({"project_root": str(base)}) if p != source]
        a = _slab_basis(source, partition["substrate_indices_1based"])
    except (ValueError, IndexError, RuntimeError, OSError, ArithmeticError) as exc:
        return dict(scan, reason=str(exc))
    if (a["poscar_sha256"] != covered["poscar_sha256"] or a["contcar_sha256"] != covered["contcar_sha256"]
            or a["xml_sha256"] != covered["output_sha256"].get("vasprun.xml")):
        return dict(scan, reason="covered_files_unverified")
    limit = scan["inspection_limit"]
    scan.update(covered_basis=a, discovered=len(dirs), truncated=len(dirs) > limit, status="review")
    scan["review_hint"] = (
        "Reuse slab_adsorbate and one candidate row's clean_slab in reference_review_only, without "
        "clean_search_root. To check a relaxation → static transfer, pass the two records as clean_relaxation "
        "and clean_slab respectively; geometry_review_input is for unresolved site correspondence only. "
        "Local inventory IDs and file pins are not execution receipts. Check parser_blockers "
        "and method_review before considering any assignment. No conflicts does not prove equivalence."
    )
    if "OUTCAR" in covered["output_sha256"]:
        scan["slab_adsorbate"] = dict(
            run_label="slab_adsorbate", task_id=covered["task_id"], output_directory=str(source),
            expected_poscar_sha256=a["poscar_sha256"], expected_contcar_sha256=a["contcar_sha256"],
            expected_output_sha256=covered["output_sha256"], expected_atom_count=sum(covered["counts"]),
        )
        if covered["execution_evidence_ref"]:
            scan["slab_adsorbate"]["execution_evidence_ref"] = covered["execution_evidence_ref"]
    for path in dirs[:limit]:
        row = dict(output_directory=str(path), assessment="unverified", conflicts=[], unresolved=[])
        scan["rows"].append(row)
        try:
            b = row["basis"] = _slab_basis(path)
        except (ValueError, IndexError, RuntimeError, OSError, ArithmeticError) as exc:
            row["unresolved"].append(str(exc))
            continue
        for key in ("composition", "freedoms"):
            if a[key] != b[key]:
                row["conflicts"].append(key)
        for key in ("input_cell", "final_cell"):
            if any(abs(x - y) > 2e-5 for u, v in zip(a[key], b[key], strict=True)
                   for x, y in zip(u, v, strict=True)):
                row["conflicts"].append(key)
        if a["sites_sha256"] != b["sites_sha256"]:
            row["unresolved"].append("initial_site_correspondence")
        elif a["masks_at_sites_sha256"] != b["masks_at_sites_sha256"]:
            row["conflicts"].append("freedoms_at_same_sites")
        for key in ("observed_mesh", "centering", "usershift"):
            x, y = a["grid"].get(key), b["grid"].get(key)
            if not x or not y:
                row["unresolved"].append(key)
            elif x != y:
                row["conflicts"].append(key)
        if not a["xml_steps"] or not b["xml_steps"]:
            row["unresolved"].append("missing_xml_step")
        if row["conflicts"]:
            row["assessment"] = "conflict"
        elif not row["unresolved"]:
            row["assessment"] = "candidate"
        if not row["conflicts"] and row["unresolved"] in ([], ["initial_site_correspondence"]):
            outcar = path / "OUTCAR"
            try:
                if outcar.is_symlink() or not outcar.is_file():
                    raise ValueError("OUTCAR_unavailable")
                stamp = file_stamp(outcar)
                if not 0 < stamp[2] <= 128_000_000:
                    raise ValueError("OUTCAR_empty_or_over_review_limit")
                outputs = {"vasprun.xml": b["xml_sha256"], "OUTCAR": digest_at(outcar, stamp)}
            except (OSError, ValueError) as exc:
                row["handoff_unavailable"] = str(exc)
                continue
            key = "geometry_review_input" if row["unresolved"] else "clean_slab"
            row[key] = dict(
                run_label="clean_slab", task_id="inventory-" + hashlib.sha256(str(path).encode()).hexdigest()[:16],
                output_directory=str(path), expected_atom_count=sum(b["composition"].values()),
                expected_poscar_sha256=b["poscar_sha256"], expected_contcar_sha256=b["contcar_sha256"],
                expected_output_sha256=outputs,
            )
    order = {"candidate": 0, "unverified": 1, "conflict": 2}
    scan["rows"].sort(key=lambda row: order[row["assessment"]])
    return scan


def _clean_transfer(
    observed: JsonDict, method: JsonDict, *, structures: tuple[bytes, bytes] | None = None,
) -> JsonDict:
    """Check the declared geometry link; the geometry source is never an energy term."""
    from chem_compute_vasp.calculation_analysis import compare_geometry_text

    parent, child = observed["clean_relaxation"], observed["clean_slab"]

    def read(row, filename):
        path = Path(row["output_directory"]) / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 8_000_000:
            raise ValueError("structure_unavailable")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row[filename.lower() + "_sha256"]:
            raise ValueError("structure_changed")
        return data

    issues, missing = [], []
    try:
        final, initial = structures or (read(parent, "CONTCAR"), read(child, "POSCAR"))
        issues.extend(compare_geometry_text(
            final.decode(), initial.decode(), {}, fixed_geometry=True,
        )["blockers"])
    except (ValueError, OSError, RuntimeError, KeyError, IndexError, ArithmeticError, StopIteration):
        missing.append("geometry_comparison_unavailable")
    for role, mode in (("clean_relaxation", "ionic_converged"), ("clean_slab", "static")):
        row = observed[role]
        if row["geometry_evidence"] != mode:
            missing.append(f"{role}:{mode}_not_proven")
        frame = row["endpoint_frame"]
        if frame["status"] == "conflict":
            issues.extend(f"{role}:{b}" for b in frame["blockers"])
        elif frame["status"] != "matched":
            missing.append(f"{role}:{frame['status']}")
        for b in row["parser_blockers"]:
            if b not in {"authorized_execution_evidence_required", "poscar_hash_unbound",
                          "contcar_hash_unbound", "expected_atom_count_unbound"}:
                missing.append(f"{role}:{b}")
    status = "conflict" if issues else "unverified" if missing else "matched"
    return dict(
        status=status, conflicts=issues, unresolved=missing,
        relaxed_contcar_sha256=parent["contcar_sha256"], static_poscar_sha256=child["poscar_sha256"],
        static_energy_ev=child["energy_ev"] if child["geometry_evidence"] == "static" else None,
        static_energy_source=child["energy_source"] if child["geometry_evidence"] == "static" else None,
        energy_method_blockers=method["blockers"],
        scope="Ordered cell, species, Direct freedoms and periodic positions (2e-5 Å) with both output frames. "
              "Compatibility is not proof of historical copying or authorization. Only matched geometry can "
              "link the static energy to this relaxation; still inspect method_review and parser_blockers. "
              "Never substitute the relaxation energy.",
    )


def _covered_partition(covered: JsonDict, indices: list[int] | None, issues: list[str]) -> JsonDict:
    partition = dict(status="not_declared")
    if indices:
        partition = dict(status="unverified", substrate_indices_1based=indices)
        count = sum(covered["counts"])
        if (0 < len(indices) < count and max(indices) <= count
                and not any("mismatch" in key or "structure_incomplete" in key for key in issues)):
            # Use the parsed group counts, not element-specific guesses or the final contact list.
            selected = set(indices)
            slab, extra = Counter(), Counter()
            i = 0
            for symbol, n in zip(covered["species"], covered["counts"], strict=True):
                matches = sum(i < j <= i + n for j in selected)
                slab[symbol] += matches
                extra[symbol] += n - matches
                i += n
            partition.update(status="declared_rows_only", substrate_atoms=dict(+slab),
                             remaining_atoms=dict(+extra))
    return partition


def review_references(arguments: JsonDict, *, energy_runs: dict[str, VaspRealOutputPackage] | None = None) -> JsonDict:
    """Inventory observations without inventing paths, reference species or a reaction."""
    from chem_compute_vasp.adsorption_method import adsorption_method_review

    if "slab_adsorbate" not in arguments:
        from servers.vasp_adsorption_inventory import review_archive

        return review_archive(arguments)

    roles = ("slab_adsorbate", "clean_slab", "isolated_adsorbate")
    observed = {}
    runs = energy_runs if energy_runs is not None else {}
    for role in (*roles, "clean_relaxation"):
        if role not in arguments:
            continue
        request = VaspRealOutputDirectoryRequest.model_validate(arguments[role])
        if request.run_label != ("clean_slab" if role == "clean_relaxation" else role):
            raise ValueError(f"{role}:run_label_mismatch")
        run = parse_vasp_real_output_directory(
            request, check_endpoint="clean_relaxation" in arguments and role in ("clean_relaxation", "clean_slab"),
        )
        if role in roles:
            runs[role] = run
        data = run.parsed_result.data
        observed[role] = _source(run) | dict(
            energy_summary=data["energy_summary"], parser_blockers=data["parser_blockers"],
            convergence=data["convergence_summary"], endpoint_frame=data["outcar_summary"].get("endpoint_frame"),
        )
        if role == "clean_relaxation":
            observed[role]["energy_settings"] = data["outcar_summary"]["adsorption_energy_settings"]
    covered = observed["slab_adsorbate"]
    partition = _covered_partition(covered, arguments.get("substrate_indices_1based"), covered["parser_blockers"])
    method = adsorption_method_review(runs)
    transfer = {}
    if "clean_relaxation" in observed:
        transfer = _clean_transfer(observed, method)
    elif observed.get("clean_slab", {}).get("geometry_evidence") == "static":
        transfer = dict(status="not_declared", scope="Fixed-geometry energy only, subject to method and "
                        "parser checks. No relaxation history established.")
    if "expected_relaxation_sha256" in arguments.get("clean_slab", {}):
        parent = observed.get("clean_relaxation")
        if not parent:
            transfer = dict(status="unverified", unresolved=["clean_relaxation_required_by_static_handoff"])
        elif arguments["clean_slab"]["expected_relaxation_sha256"] != {
            "POSCAR": parent["poscar_sha256"], "CONTCAR": parent["contcar_sha256"], **parent["output_sha256"],
        }:
            transfer["status"] = "conflict"
            transfer["conflicts"].append("clean_relaxation_handoff_changed")
    missing = [role for role in roles if role not in observed]
    return dict(
        status="review", task_id=arguments["task_id"], tool="vasp_real_adsorption_qualify",
        reference_review_only=True, observations=observed, covered_partition=partition,
        method_review=method,
        **({"clean_geometry_transfer": transfer} if transfer else {}),
        **({"clean_search": _clean_candidates(arguments["clean_search_root"], covered, partition)}
           if "clean_search_root" in arguments else {}),
        missing_for_absolute=missing, adsorption_energy_ev=None,
        supplied_without_energy=[role for role, row in observed.items() if row["energy_ev"] is None],
        declared_basis={k: arguments[k] for k in ("reference_state_ref", "method_profile_ref",
                        "structure_package_ref", "isolated_reference_units") if k in arguments},
        next_check="Search existing records first. Confirm the matching clean cell, geometry protocol, "
                   "method and sampling. Specify the reservoir, spin and balanced coefficient; "
                   "atom counts alone do not determine reference species. Reuse compatible records "
                   "before considering missing calculations.",
        scope="Raw per-cell observations, not a site assignment or reference validation. The three-run "
              "route uses covered - clean - n isolated with positive integer or explicit rational n, TOTEN or "
              "e_fr_energy only. Do not mix sigma->0 or entropy-free values, round fractional coefficients "
              "or infer thermochemical free energies. Missing roles mean not supplied, not absent on disk.",
        publication_ready=False, can_promote_to_success=False, can_promote_to_claim_evidence=False,
    )


def _covered_settings(row: JsonDict, root: Path, issues: list[str], key: str) -> None:
    from chem_compute_vasp.text_output import stream_vasprun_summary

    if "vasprun.xml" in row["output_sha256"]:
        xml = stream_vasprun_summary(root / "vasprun.xml")
        if xml["status"] != "ok" or xml["source_sha256"] != row["output_sha256"]["vasprun.xml"]:
            issues.append(f"{key}:settings_source_unverified")
        row["kpoints_generation"] = xml.get("kpoints_generation")
        settings = xml.get("method_settings", {}).get("parameters", {})
        row["method_parameters"] = {
            k: settings[k] for k in ("GGA", "METAGGA", "ENCUT", "ENMAX", "ISPIN", "NELECT", "ISMEAR",
                                     "SIGMA", "IVDW", "LSORBIT", "LNONCOLLINEAR", "LDIPOL", "IDIPOL")
            if k in settings
        }


def compare_configurations(arguments: JsonDict) -> JsonDict:
    """Pair covered cells directly. Neither a missing nor an unused reference is zero."""
    from chem_compute_vasp.adsorption_method import configuration_method_review

    from servers.structure_poscar import _parse_poscar_bytes

    items = arguments["slab_adsorbate"]
    flags = arguments["periodic_boundary_flags"]
    if not isinstance(items, list) or len(items) != 2 or sum(flags) != 2:
        raise ValueError("configuration_only_requires_two_runs_and_surface_axes")
    refs = {k: arguments[k] for k in ("method_profile_ref", "structure_package_ref", "reference_state_ref")}
    if not all(v.strip() for v in refs.values()):
        raise ValueError("declare_shared_method_surface_and_adsorbate_unit")
    issues = []
    runs = {}
    rows = []
    frames = {}
    evidence = {}
    for i, item in enumerate(items, 1):
        key = f"covered_{i}"
        root = Path(item["output_directory"]).expanduser()
        poscar = root / "POSCAR"
        payload = {"POSCAR": poscar.read_bytes()} if poscar.is_file() else {}
        evidence[key] = {}
        run = runs[key] = parse_vasp_real_output_directory(
            VaspRealOutputDirectoryRequest.model_validate(item), contents=payload, check_endpoint=True, pair_out=evidence[key],
        )
        data = run.parsed_result.data
        row = _source(run)
        row.update(index=i, isolated_reference_units=item["isolated_reference_units"],
                   adsorbed_faces=item.get("adsorbed_faces"), endpoint_frame=data["outcar_summary"]["endpoint_frame"],
                   cell_angstrom=data["contcar_summary"].get("lattice_angstrom"), blockers=data["parser_blockers"])
        rows.append(row)
        issues.extend(f"{key}:{reason}" for reason in row["blockers"])
        if row["geometry_evidence"] == "unverified" or row["energy_ev"] is None:
            issues.append(f"{key}:unconfirmed_result")
        if item.get("structure_package_ref", refs["structure_package_ref"]) != refs["structure_package_ref"]:
            issues.append(f"{key}:different_structure_package")
        if not row["adsorbed_faces"] or not item.get("coverage_known", arguments.get("coverage_known")):
            issues.append(f"{key}:coverage_unknown")
        indices = arguments.get("substrate_indices_1based")
        if item.get("candidate_manifest_path"):
            site = row["initial_site"] = _initial_site(row, item, components=True)
            mapped = site.get("substrate_indices_1based")
            if not mapped or (indices and sorted(indices) != sorted(mapped)):
                issues.append(f"{key}:unverified_substrate_map")
            indices = mapped
        if row["geometry_evidence"] == "ionic_converged":
            force = data["force_summary"]["outcar_active_max_force_ev_per_ang"]
            if force is None:
                force = data["force_summary"]["selected_max_force_ev_per_ang"]
            row["max_force_ev_per_ang"] = force
            if force is None or force > arguments.get("force_threshold_ev_per_ang", .05):
                issues.append(f"{key}:relaxed_force_threshold_not_met")
        _covered_settings(row, root, issues, key)
        if indices and "POSCAR" in payload:
            pos = _parse_poscar_bytes(payload["POSCAR"])
            symbols = pos["atom_symbols"]
            if 0 < len(indices) < len(symbols) and max(indices) <= len(symbols):
                slab = set(indices)
                row["substrate_indices_1based"] = sorted(slab)
                adsorbate = Counter(symbol for j, symbol in enumerate(symbols, 1) if j not in slab)
                if any(n % row["isolated_reference_units"] for n in adsorbate.values()):
                    issues.append(f"{key}:non_integral_atoms_per_reference_unit")
                basis = [pos["lattice"], symbols, [(j, pos["fractional"][j-1]) for j in sorted(slab)]]
                if row["geometry_evidence"] != "static":
                    basis.append(pos["selective_flags"])
                row["input_slab_sha256"] = hashlib.sha256(json.dumps(basis).encode()).hexdigest()
        if not row.get("input_slab_sha256"):
            issues.append(f"{key}:provide_builder_manifest_or_substrate_indices_1based")
        if "endpoint_check" in arguments:
            row["final_site"] = _endpoint(row, item, arguments["endpoint_check"], flags, frames)
    a, b = rows
    if a["task_id"] == b["task_id"] or a["output_directory"] == b["output_directory"]:
        issues.append("duplicate_covered_run")
    for field in ("species", "counts", "cell_angstrom", "isolated_reference_units", "adsorbed_faces",
                  "geometry_evidence", "energy_source", "input_slab_sha256", "method_parameters", "kpoints_generation"):
        if a.get(field) != b.get(field):
            issues.append(f"changed_{field}")
    if a.get("initial_site", {}).get("component_sources") != b.get("initial_site", {}).get("component_sources"):
        issues.append("changed_builder_sources")
    method = configuration_method_review(runs, evidence)
    issues.extend(method["blockers"])
    summary = (_endpoint_summary(rows, frames, arguments["endpoint_check"], configuration_only=True)
               if "endpoint_check" in arguments else {})
    pair = dict(status="unavailable", blockers=issues, method_review=method,
                site_interpretation=_site_interpretation(summary, rows, frames),
                difference="second_minus_first", energy_convention="electronic_free_energy_TOTEN_or_e_fr_energy",
                declared_common_basis=refs, periodic_boundary_flags=flags)
    if not issues:
        delta = b["energy_ev"] - a["energy_ev"]
        if not math.isfinite(delta):
            raise ValueError("non_finite_configuration_difference")
        pair.update(status="review", geometry_evidence=a["geometry_evidence"], delta_ev_per_cell=delta,
                    delta_ev_per_declared_unit=delta / a["isolated_reference_units"],
                    cancellation="Only with the same clean cell and n identical reference units: "
                                 "(E2 - Eclean - n Eref) - (E1 - Eclean - n Eref) = E2 - E1.")
        # Suggest a separate read only. Identical ISPIN does not fix the final magnetic order.
        params = [item["parameters"] for item in evidence.values()]
        if all(
            set(tags.get("ISPIN", {}).values()) == {"2"}
            and all(value.strip(".").upper() in {"F", "FALSE"}
                    for flag in ("LSORBIT", "LNONCOLLINEAR") for value in tags.get(flag, {}).values())
            for tags in params
        ) and all(row["endpoint_frame"]["status"] == "matched" for row in rows):
            pair["local_moment_review"] = {
                "status": "not_checked",
                "tool": "vasp_soc_magnetism_check",
                "runs": [
                    dict(task_id=row["task_id"],
                         arguments=dict(workdir=row["output_directory"], include_site_moments=True),
                         expected_outcar_sha256=row["output_sha256"]["OUTCAR"],
                         expected_structure_sha256=row["contcar_sha256"])
                    for row in rows
                ],
                "check": (
                    "For collinear runs only, require site_magnetization.status=ok, matched geometry_check "
                    "and species_check, and outcar_sha256 and structure_sha256 matching each row's OUTCAR "
                    "and CONTCAR. Otherwise report unknown. Confirm atom correspondence before comparing "
                    "moments_mu_b[i-1] for substrate_indices_1based i. Distinguish global reversal from "
                    "local changes. Equal total moments do not establish equal order. Compare final contacts "
                    "with endpoint_check separately; the energy difference does not isolate a site effect."
                ),
            }
    return dict(
        status="partial" if issues else "review", task_id=arguments["task_id"], tool="vasp_real_adsorption_qualify",
        rows=rows, configuration_comparison=pair, adsorption_energy_ev=None,
        **({"endpoint_summary": summary} if summary else {}),
        references_not_read=["clean_slab", "isolated_adsorbate"],
        missing_for_absolute=[k for k in ("clean_slab", "isolated_adsorbate") if k not in arguments],
        scope="Covered cell difference under declared common method, sampling and reference unit. "
              "Per unit means per molecule only for a one-molecule reference. XML checks "
              "are partial; verify POTCAR and k grid. Static is fixed geometry. No final site assignment, "
              "absolute adsorption energy, incremental binding, stability or thermochemical free energy.",
        publication_ready=False, can_promote_to_success=False, can_promote_to_claim_evidence=False,
    )


def compare_surfaces(left: JsonDict, first: JsonDict, right: JsonDict, second: JsonDict) -> JsonDict:
    """Subtract normalized differences only, using the same parsed bytes as the two row reports."""
    from chem_compute_vasp.adsorption_method import adsorption_method_review

    if any(not isinstance(q["slab_adsorbate"], list) or len(q["slab_adsorbate"]) != 1 for q in (left, right)):
        raise ValueError("compare_surface_requires_one_covered_run_per_surface")
    a_runs: dict[int, VaspRealOutputPackage] = {}
    b_runs: dict[int, VaspRealOutputPackage] = {}
    result = comparison(left, first, runs=a_runs)
    other = comparison(right, second, runs=b_runs)
    result["scope"] = ("Top-level status, CSV and plot cover the first surface only. "
                       "Use surface_comparison.status for the pair. " + result["scope"])
    a, b = result["rows"][0], other["rows"][0]
    ref_a, ref_b = result["references"], other["references"]
    blockers = []
    pair = result["surface_comparison"] = dict(
        status="unavailable", blockers=blockers, other_task_id=other["task_id"],
        other_references=ref_b, other_row=b, direction="other_minus_first",
        scope="Differences of adsorption energies, not total energies or surface energies. "
              "Per reference unit is per molecule only for a one-molecule reference. "
              "Compare coverage, constraints and final states separately; no facet ranking. "
              "Declared method profile and explicit XML checks do not establish numerical convergence.",
    )
    identity = ("task_id", "execution_evidence_ref", "poscar_sha256", "contcar_sha256", "output_sha256")
    clean_a, clean_b = ref_a["clean_slab"], ref_b["clean_slab"]
    same_clean = (
        all(clean_a[k] and clean_a[k] == clean_b[k] for k in identity)
        and set(clean_a["output_sha256"]) == {"OUTCAR", "vasprun.xml"}
    )
    reference = pair["reference_review"] = {
        "same_clean_task_and_artifacts": same_clean,
        "energy_convention": result["energy_convention"],
        "scope": "A shared clean source does not establish compatible methods or reference states. "
                 "No vibrational, thermal, standard-state or reservoir corrections are included.",
    }
    if same_clean and all(row.get("reference_balance", {}).get("status") == "balanced" for row in (a, b)):
        change = Counter(b["compositions"]["slab_adsorbate"])
        change.subtract(a["compositions"]["slab_adsorbate"])
        reference["other_minus_first_atoms_per_cell"] = {k: v for k, v in change.items() if v}
        if any(change.values()):
            reference["next_check"] = (
                "For conversion of the first covered cell to the other, specify sources for added atoms "
                "and sinks for removed atoms. A normalized adsorption difference is not this reaction energy."
            )
    for key in ("reference_state_ref", "method_profile_ref"):
        if ref_a[key] != ref_b[key]:
            blockers.append("different_" + key)
    gas_a, gas_b = ref_a["isolated_adsorbate"], ref_b["isolated_adsorbate"]
    # Equal energies or formulas cannot identify a shared gas calculation.
    if any(gas_a[key] != gas_b[key] for key in identity):
        blockers.append("different_isolated_source")
    if any(a.get(k) == b.get(k) for k in ("task_id", "output_directory")):
        blockers.append("covered_run_reused")
    for role, x, y in (("clean_slab", ref_a["clean_slab"], ref_b["clean_slab"]),
                       ("isolated_adsorbate", gas_a, gas_b), ("slab_adsorbate", a, b)):
        if x.get("geometry_evidence") != y.get("geometry_evidence"):
            blockers.append("different_geometry_evidence:" + role)
    for name, row in (("first", a), ("other", b)):
        if row["status"] != "review" and "fixed_geometry_review" not in row:
            blockers.append(name + "_normalization_unavailable")
    if a_runs and b_runs:
        review = adsorption_method_review({
            "first_clean": first["clean_slab"], "first_covered": a_runs[1],
            "other_clean": second["clean_slab"], "other_covered": b_runs[1],
        })
        if review["blockers"]:
            pair["method_conflicts"] = review["conflicts"]
            blockers.extend(review["blockers"])
    if not blockers:
        x, y = a.get("fixed_geometry_review", a), b.get("fixed_geometry_review", b)
        density = "reference_units_per_adsorbed_angstrom2"
        delta = {key: y[key] - x[key] for key in (
            "adsorption_energy_ev_per_reference_unit", "adsorption_energy_ev_per_adsorbed_angstrom2",
        )}
        if not all(map(math.isfinite, delta.values())):
            blockers.append("nonfinite_normalized_difference")
        else:
            pair.update(
                status="review", geometry_evidence=a["geometry_evidence"], difference=delta,
                reference_units_per_adsorbed_angstrom2=dict(first=x[density], other=y[density]),
                same_areal_density=math.isclose(x[density], y[density]),
                same_adsorbed_face_count=a["adsorbed_faces"] == b["adsorbed_faces"],
            )
    return result


def comparison(
    arguments: JsonDict, common: JsonDict, *, runs: dict[int, VaspRealOutputPackage] | None = None,
) -> JsonDict:
    import numpy as np

    items = arguments["slab_adsorbate"]
    shared = arguments.get("isolated_reference_units")
    if shared is not None and (
        not isinstance(shared, str) or any("isolated_reference_units" in item for item in items)
        or arguments.get("plot_basis") == "coverage" or "compare_surface" in arguments
    ):
        raise ValueError("shared_fraction_requires_site_tasks_without_individual_counts")
    if not 1 <= len(items) <= 32:
        raise ValueError(
            "adsorption_series_requires_one_to_32_runs_with_individual_reference_counts"
        )
    flags = arguments.get("periodic_boundary_flags", [])
    axes = [i for i, active in enumerate(flags) if active is True]
    clean = common["clean_slab"]
    lattice = clean.parsed_result.data["contcar_summary"].get("lattice_angstrom")
    area = None
    if lattice and len(flags) == 3 and len(axes) == 2:
        area = float(np.linalg.norm(np.cross(*(lattice[i] for i in axes))))
        if not 0 < area < math.inf:
            area = None
    references = {k: _source(common[k]) for k in ("clean_slab", "isolated_adsorbate")}
    references.update(
        method_profile_ref=common["method_profile_ref"],
        reference_state_ref=common["reference_state_ref"],
        periodic_boundary_flags=flags,
        projected_area_angstrom2=area,
    )
    references["reference_pair_id"] = _reference_pair_id(references)
    counts = Counter(item["task_id"] for item in items)
    rows: list[JsonDict] = []
    eligible: list[JsonDict] = []
    if runs is None:
        runs = {}
    frames: dict[int, JsonDict] = {}
    by_directory: dict[str, list[tuple[JsonDict, JsonDict]]] = defaultdict(list)
    for i, item in enumerate(items, 1):
        units, faces = shared or item["isolated_reference_units"], item.get("adsorbed_faces")
        row: JsonDict = dict(
            index=i,
            task_id=item["task_id"],
            output_directory=item["output_directory"],
            isolated_reference_units=units,
            adsorbed_faces=faces,
            status="excluded",
        )
        rows.append(row)
        try:
            run = {k: item[k] for k in VaspRealOutputDirectoryRequest.model_fields if k in item}
            inspect = "endpoint_check" in arguments and bool(
                item.get("candidate_manifest_path") or item.get("substrate_indices_1based")
            )
            covered = parse_vasp_real_output_directory(
                VaspRealOutputDirectoryRequest.model_validate(run), check_endpoint=inspect,
            )
            row.update(_source(covered))
            if frame := covered.parsed_result.data["outcar_summary"].get("endpoint_frame"):
                row["endpoint_frame"] = frame
            if item["output_directory"] != covered.output_directory:
                row["requested_output_directory"] = item["output_directory"]
            if item.get("candidate_manifest_path"):
                site = row["initial_site"] = _initial_site(row, item)
                if site["status"] == "matched_input":
                    site["clean_reference_byte_matches"] = [
                        name for name in ("POSCAR", "CONTCAR")
                        if "sha256:" + (references["clean_slab"].get(name.lower() + "_sha256") or "")
                        == site["source_sha256"]
                    ]
            settings = {
                **common,
                **{k: item[k] for k in ("structure_package_ref", "coverage_known") if k in item},
            }
            request = VaspRealAdsorptionAnalysisRequest(
                **settings,
                task_id=covered.task_id,
                slab_adsorbate=covered,
                isolated_reference_units=units,
            )
            report = analyze_vasp_real_adsorption_outputs(request).report
            if "endpoint_check" in arguments:
                if indices := item.get("substrate_indices_1based"):
                    partition = _covered_partition(row, indices, covered.parsed_result.data["parser_blockers"])
                    if partition.get("substrate_atoms") != report["compositions"]["clean_slab"]:
                        row["final_site"] = dict(assessment="unverified", reason="unverified_clean_partition")
                    else:
                        row["substrate_indices_1based"] = sorted(indices)
                if "final_site" not in row:
                    row["final_site"] = _endpoint(row, item, arguments["endpoint_check"], flags, frames)
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            row["blockers"] = ["covered_run_unreadable_or_invalid"]
            continue
        row.update(
            {
                k: report[k]
                for k in (
                    "structure_package_ref",
                    "compositions",
                    "reference_balance",
                    "method_review",
                    "surface_review",
                    "force_values_ev_per_ang",
                    "force_threshold_ev_per_ang",
                    "qualification_status",
                    "blockers",
                )
            }
        )
        issues = list(row["blockers"])
        if shared:
            if row["structure_package_ref"] != common["structure_package_ref"]:
                issues.append("different_structure_package")
            try:
                _covered_settings(row, Path(covered.output_directory), issues, "covered")
            except (ValueError, OSError, ArithmeticError):
                issues.append("covered:settings_source_unverified")
        if len({clean.task_id, common["isolated_adsorbate"].task_id, covered.task_id}) != 3:
            issues.append("ambiguous_task_id")
        if area is None:
            issues.append("shared_surface_basis_unavailable")
        if type(faces) is not int or faces not in (1, 2):
            issues.append("adsorbed_faces_required")
        row["blockers"] = list(issues)
        if counts[covered.task_id] != 1 and "ambiguous_task_id" not in issues:
            row["blockers"].append("ambiguous_task_id")
        delta = report["adsorption_energy_ev"]
        # Keep the independent three-single-point difference already calculated
        # by the single-run analyzer, never as a relaxed adsorption result.
        static_roles = [role for role, source in (
            ("clean_slab", references["clean_slab"]), ("isolated_adsorbate", references["isolated_adsorbate"]),
            ("slab_adsorbate", row),
        ) if source["geometry_evidence"] == "static"]
        only_static_gaps = bool(static_roles) and set(row["blockers"]) == {
            f"{role}:ionic_convergence_not_proven" for role in static_roles
        }
        static_only = only_static_gaps and len(static_roles) == 3
        if only_static_gaps and not static_only and isinstance(delta, float):
            row["mixed_geometry_review"] = dict(
                static_roles=static_roles, electronic_difference_ev_per_cell=delta,
                energy_convention=report["energy_convention"],
                scope="Check the static input against the intended relaxed geometry. Not a fully relaxed "
                      "qualification, site ranking or thermochemical free energy.",
            )
        if (issues and not static_only) or area is None or not isinstance(delta, float):
            continue
        normalization = dict(
            adsorption_energy_ev=delta,
            adsorption_energy_ev_per_reference_unit=report["adsorption_energy_ev_per_reference_unit"],
            adsorbed_area_angstrom2=area * faces,
            reference_units_per_adsorbed_angstrom2=float(Fraction(units)) / (area * faces),
            adsorption_energy_ev_per_adsorbed_angstrom2=delta / (area * faces),
        )
        runs[i] = covered
        by_directory[covered.output_directory].append((row, normalization))

    # Both energy bases require the same output-directory identity check. The
    # references are intentionally shared. Do not deduplicate by numeric values.
    for entries in by_directory.values():
        if len(entries) == 1:
            row, normalization = entries[0]
            if row["blockers"]:
                if "ambiguous_task_id" not in row["blockers"] and row["geometry_evidence"] == "static":
                    row["fixed_geometry_review"] = normalization
                continue
            row.update(status="review", **normalization)
            eligible.append(row)
            continue
        tasks = [entry["task_id"] for entry, _ in entries]
        for row, normalization in entries:
            row["blockers"].append("ambiguous_covered_output_directory")
            row["sharing_task_ids"] = tasks
            row["declared_basis_only"] = normalization
    site_series = {}
    if shared:
        from chem_compute_vasp.adsorption_method import adsorption_method_review

        # Independent calculations may both pass when the references lack tags.
        # Do not put contradictory covered methods into a single site plot.
        references["isolated_reference_units"] = shared
        review = adsorption_method_review({str(r["index"]): runs[r["index"]] for r in eligible})
        blockers = list(review["blockers"])
        for field in ("adsorbed_faces", "energy_source", "method_parameters", "kpoints_generation"):
            if any(r.get(field) != eligible[0].get(field) for r in eligible[1:]):
                blockers.append(f"changed_{field}")
        site_series = dict(
            blockers=blockers, method_conflicts=review["conflicts"], isolated_reference_units=shared,
            scope="One declared coefficient per covered cell. Differences are relative to the first "
                  "eligible row, eV/cell, not per whole reference unit. Check final contacts separately; "
                  "no increments, site identity or stability inference.",
        )
        if not blockers and len(eligible) >= 2:
            site_series.update(first_index=eligible[0]["index"], differences_ev_per_cell=[
                dict(index=r["index"], minus_first=r["adsorption_energy_ev"] - eligible[0]["adsorption_energy_ev"])
                for r in eligible[1:]
            ])
        if blockers:
            for row in eligible:
                row["site_series_blockers"] = blockers
            eligible = []
    else:
        _increments(rows, references, runs, common["isolated_adsorbate"])
    return {
        "status": "review" if len(rows) == len(eligible) else "partial" if eligible else "blocked",
        "task_id": arguments["task_id"],
        "tool": "vasp_real_adsorption_qualify",
        "references": references,
        "rows": rows,
        **({"endpoint_summary": _endpoint_summary(rows, frames, arguments["endpoint_check"])}
           if "endpoint_check" in arguments else {}),
        "energy_convention": "electronic_free_energy_TOTEN_or_e_fr_energy",
        **({"site_series": site_series} if shared else {
            "increment_convention": "E(N) - E(N-1) - E(isolated), eV for one added reference unit. "
            "N=0 is the clean slab. Requires one eligible predecessor at the same declared face count for N>1. "
            "Specified endpoints may rearrange; not a derivative, site binding energy or equilibrium prediction.",
        }),
        "scope": "Declared tasks, not verified final site occupations. Area averages over declared adsorbed faces. "
        "fixed_geometry_review: three single points only, outside the relaxation gate and plot. "
        "Compare facets against their own clean cells and a common isolated reference, not covered totals. "
        "Repeated covered directories: declared_basis_only is a recalculation, not an independent run. "
        "No cross-coverage ranking, thermochemical correction or activity inference.",
        "publication_ready": False,
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
        **_export(references, rows, eligible, coverage=arguments.get("plot_basis") == "coverage"),
    }


def _export(references: JsonDict, rows: list[JsonDict], eligible: list[JsonDict], *, coverage: bool) -> JsonDict:
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSeriesStyle,
        PlotSource,
        ScientificPlot,
    )

    fields = [
        "index",
        "task_id",
        "status",
        "isolated_reference_units",
        "adsorbed_faces",
        "adsorbed_area_angstrom2",
        "reference_units_per_adsorbed_angstrom2",
        "adsorption_energy_ev",
        "adsorption_energy_ev_per_reference_unit",
        "adsorption_energy_ev_per_adsorbed_angstrom2",
        "output_directory",
        "poscar_sha256",
        "contcar_sha256",
        "structure_package_ref",
        "energy_ev",
        "energy_source",
        "reference_balance",
        "geometry_evidence",
        "output_sha256",
        "fixed_geometry_review",
        "species",
        "counts",
        "blockers",
        "method_conflicts",
        "requested_output_directory",
        "sharing_task_ids",
        "declared_basis_only",
        "increment",
        "incremental_adsorption_energy_ev",
    ]
    if any("mixed_geometry_review" in row for row in rows):
        fields.append("mixed_geometry_review")
    if "isolated_reference_units" in references:
        fields = [k for k in fields if k not in ("increment", "incremental_adsorption_energy_ev")]
        fields.append("site_series_blockers")
    if any("initial_site" in row for row in rows):
        fields.extend(("initial_site", "initial_site_type", "initial_slab_atoms_1based"))
    if any("endpoint_frame" in row for row in rows):
        fields.append("endpoint_frame")
    if any("final_site" in row for row in rows):
        fields.extend(("final_site", "final_contact_assessment"))
    table = StringIO()
    writer = csv.writer(table, lineterminator="\n")
    shared = {
        k: references[k]
        for k in ("reference_state_ref", "method_profile_ref", "projected_area_angstrom2", "reference_pair_id")
    }
    for role in ("clean_slab", "isolated_adsorbate"):
        for field in (
            "task_id",
            "output_directory",
            "contcar_sha256",
            "energy_ev",
            "energy_source",
            "geometry_evidence",
            "output_sha256",
            "species",
            "counts",
        ):
            shared[role + "_" + field] = references[role][field]
    writer.writerow([*fields, *shared])

    def safe(value: object) -> object:
        if isinstance(value, (list, dict)):
            return json.dumps(value)
        if isinstance(value, str) and value.lstrip().startswith(("=", "-", "+", "@")):
            return "'" + value
        return value

    for row in rows:
        exported = dict(row, method_conflicts=row.get("method_review", {}).get("conflicts", []))
        site = row.get("initial_site", {})
        exported.update(initial_site_type=site.get("type"), initial_slab_atoms_1based=site.get("slab_atoms_1based"))
        exported["final_contact_assessment"] = row.get("final_site", {}).get("assessment")
        writer.writerow([safe(exported.get(k)) for k in fields] + [safe(v) for v in shared.values()])
    output: JsonDict = {
        "csv": table.getvalue(),
        "csv_sha256": hashlib.sha256(table.getvalue().encode()).hexdigest(),
    }
    if not eligible:
        return output
    key = hashlib.sha256(
        json.dumps([references, rows], sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:20]
    by_cell = "isolated_reference_units" in references
    unit = "eV/covered cell" if by_cell else "eV/reference unit"
    datasets = []

    def series(group, label, suffix, metric, style):
        datasets.append(PlotDataset(
            dataset_id=f"ads-{key}-{suffix}",
            label=label,
            y_unit=unit,
            style=style,
            source=PlotSource(
                engine="vasp",
                data_status="bounded_electronic_energy_review",
                data_note=metric if coverage else None,
                analysis_input_identity={"references": references},
                point_sources={str(r["index"]): r for r in group},
            ),
            points=[
                PlotPoint(point_id=str(r["index"]), x=r["isolated_reference_units" if coverage else "index"],
                          y=r[metric])
                for r in group
            ],
        ))

    mean = "adsorption_energy_ev" if by_cell else "adsorption_energy_ev_per_reference_unit"
    increment = "incremental_adsorption_energy_ev"
    groups: dict[tuple[int, int], list[JsonDict]] = defaultdict(list)
    for row in eligible:
        groups[0 if coverage else row["isolated_reference_units"], row["adsorbed_faces"]].append(row)
    connect = coverage and len(groups) == 1 and len(eligible) > 1
    for (n, faces), group in groups.items():
        if not coverage:
            series(group, f"N={n}, faces={faces}", f"{n}-{faces}".replace("/", "-"), mean, PlotSeriesStyle(marker="circle"))
            continue
        ordered = sorted(group, key=lambda r: r["isolated_reference_units"])
        steps = [r for r in ordered if increment in r]
        # Only a single complete predecessor chain has unambiguous line segments.
        connect = connect and len(steps) == len(ordered) and all(
            current["increment"].get("from_index") == previous["index"]
            for previous, current in pairwise(ordered)
        )
        series(ordered, f"Mean per unit, faces={faces}", f"mean-{faces}", mean,
               PlotSeriesStyle(marker="circle", marker_size_pt=12))
        if steps:
            series(steps, f"Increment (+1 unit), faces={faces}", f"step-{faces}", increment,
                   PlotSeriesStyle(marker="diamond", marker_size_pt=6, marker_hollow=False, dash="dash"))
    span = eligible[-1]["index"] - eligible[0]["index"] + 1
    with_sites = any("initial_site" in row for row in eligible)
    short = span > 6 or any(
        len(row["task_id"]) > 12 or any(char in row["task_id"] for char in "/\\\n\r")
        for row in eligible
    )
    axis = PlotAxis(
        label="Task index" if short else "Task",
        tick_labels={r["index"]: str(r["index"]) if short else r["task_id"] for r in eligible},
    )
    review_count = sum(_label_review(r) for r in eligible if "final_site" in r)
    final_sites = not coverage and any("final_site" in r for r in eligible)
    if final_sites:
        ticks = {r["index"]: f'{r["index"]}\n{r.get("initial_site", {}).get("type", "?")} > '
                 f'{r["final_site"]["assessment"]}' for r in eligible}
        if len(eligible) > 8:
            ticks = {r["index"]: str(r["index"]) + ("*" if _label_review(r) else "") for r in eligible}
            axis = PlotAxis(label="Task index (* review initial label; see CSV)", tick_labels=ticks)
        elif len(eligible) > 3 or any(len(t.splitlines()[-1]) > 24 for t in ticks.values()):
            short_labels = {"top_like": "top-like", "bridge_like": "bridge-like", "no_contact": "none",
                            "possible_dissociation": "split?", "ambiguous_mapping": "map?"}
            ticks = {
                r["index"]: f'{r["index"]}\n{short_labels.get(r["final_site"]["assessment"], "?")}'
                for r in eligible
            }
            axis = PlotAxis(label="Task index / final contacts (see CSV)", tick_labels=ticks)
        else:
            axis = PlotAxis(label="Task index / initial site > final contacts", tick_labels=ticks)
    elif with_sites and not coverage:
        ticks = {}
        for row in eligible:
            site = row.get("initial_site", {})
            label = site.get("type", "?")
            atoms = "+".join(map(str, site.get("slab_atoms_1based", [])))
            if short:
                ticks[row["index"]] = f'{row["index"]}\n{label[0].upper()}'
            else:
                detail = f"{label} {atoms}" if atoms and len(atoms) <= 7 else label
                ticks[row["index"]] = f'{row["task_id"]}\n{detail}'
        title = "Task index / initial site (top, bridge, hollow)" if short else "Task / initial site"
        if any(not row.get("initial_site", {}).get("type") for row in eligible):
            title += "  (? unverified)"
        axis = PlotAxis(label=title, tick_labels=ticks)
    if coverage:
        counts = sorted({r["isolated_reference_units"] for r in eligible})
        axis = PlotAxis(label="Reference units per cell (N)", minor_ticks=0,
                        tick_labels={n: str(n) for n in counts} if len(counts) <= 10 else {})
    repeated = any(len(r.get("final_site", {}).get("geometry_group_indices", [])) > 1 for r in eligible)
    if review_count or repeated:
        connect = False
    doc = ScientificPlot(
        figure_id=("adsorption-coverage-" if coverage else "adsorption-") + key,
        title=(
            ("Adsorption energy by coverage (electronic only)\n" if coverage else
             "Adsorption energy by collected task (electronic only)\n") +
            f"Clean: {_reference_formula(references['clean_slab'])}  |  "
            f"Ref: {_reference_formula(references['isolated_adsorbate'])}  |  "
            f"Pair: {references['reference_pair_id']}"
            + (f"\nReview initial site labels: {review_count}/{len(eligible)} tasks (see CSV)" if review_count else "")
            + ("\nPossible repeated endpoints (see CSV)" if repeated else "")
        ),
        kind="line" if connect else "scatter",
        x_axis=axis,
        y_axis=PlotAxis(label="Adsorption energy" if coverage or by_cell else "Mean adsorption energy", unit=unit),
        datasets=datasets,
    )
    doc.style.title_font.size_pt = 14
    if coverage:
        doc.style.legend_font.size_pt = 12
        doc.style.axis_font.size_pt = 16
        doc.style.tick_font.size_pt = 12
    elif with_sites or short or final_sites:
        doc.style.tick_font.size_pt = 10 if span > 12 or final_sites else 12
        doc.style.axis_font.size_pt = 16
    return dict(
        output,
        document=doc.model_dump(mode="json", exclude_none=True),
        figure_identity=doc.identity(),
    )
