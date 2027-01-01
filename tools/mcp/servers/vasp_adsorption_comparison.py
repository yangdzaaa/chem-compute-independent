"""Read-only comparison of covered cells against one collected pair of references."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from io import StringIO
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
    return {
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


def _initial_site(row: JsonDict, item: JsonDict) -> JsonDict:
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


def comparison(arguments: JsonDict, common: JsonDict) -> JsonDict:
    import numpy as np

    items = arguments["slab_adsorbate"]
    if not 1 <= len(items) <= 32 or "isolated_reference_units" in arguments:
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
    by_directory: dict[str, list[tuple[JsonDict, JsonDict]]] = defaultdict(list)
    for i, item in enumerate(items, 1):
        units, faces = item["isolated_reference_units"], item.get("adsorbed_faces")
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
            covered = parse_vasp_real_output_directory(
                VaspRealOutputDirectoryRequest.model_validate(run)
            )
            row.update(_source(covered))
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
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            row["blockers"] = ["covered_run_unreadable_or_invalid"]
            continue
        row.update(
            {
                k: report[k]
                for k in (
                    "structure_package_ref",
                    "compositions",
                    "method_review",
                    "force_values_ev_per_ang",
                    "force_threshold_ev_per_ang",
                    "qualification_status",
                    "blockers",
                )
            }
        )
        issues = list(row["blockers"])
        if len({clean.task_id, common["isolated_adsorbate"].task_id, covered.task_id}) != 3:
            issues.append("ambiguous_task_id")
        if area is None:
            issues.append("shared_surface_basis_unavailable")
        if type(faces) is not int or faces not in (1, 2):
            issues.append("adsorbed_faces_required")
        cell = covered.parsed_result.data["contcar_summary"].get("lattice_angstrom")
        if cell and lattice and not np.allclose(cell, lattice, atol=2e-5, rtol=0):
            issues.append("covered_clean_cell_mismatch")
        row["blockers"] = list(issues)
        if counts[covered.task_id] != 1 and "ambiguous_task_id" not in issues:
            row["blockers"].append("ambiguous_task_id")
        delta = report["adsorption_energy_ev"]
        if issues or area is None or not isinstance(delta, float):
            continue
        normalization = dict(
            adsorption_energy_ev=delta,
            adsorption_energy_ev_per_reference_unit=delta / units,
            adsorbed_area_angstrom2=area * faces,
            reference_units_per_adsorbed_angstrom2=units / (area * faces),
            adsorption_energy_ev_per_adsorbed_angstrom2=delta / (area * faces),
        )
        by_directory[covered.output_directory].append((row, normalization))

    # Only otherwise qualified covered calculations enter the identity check. The
    # references are intentionally shared. Do not deduplicate by numeric values.
    for entries in by_directory.values():
        if len(entries) == 1:
            row, normalization = entries[0]
            if row["blockers"]:
                continue
            row.update(status="review", **normalization)
            eligible.append(row)
            continue
        tasks = [entry["task_id"] for entry, _ in entries]
        for row, normalization in entries:
            row["blockers"].append("ambiguous_covered_output_directory")
            row["sharing_task_ids"] = tasks
            row["declared_basis_only"] = normalization
    return {
        "status": "review" if len(rows) == len(eligible) else "partial" if eligible else "blocked",
        "task_id": arguments["task_id"],
        "tool": "vasp_real_adsorption_qualify",
        "references": references,
        "rows": rows,
        "energy_convention": "electronic_free_energy_TOTEN_or_e_fr_energy",
        "scope": "Declared tasks, not verified final site occupations. Area averages over declared adsorbed faces. "
        "Repeated covered directories: declared_basis_only is a recalculation, not an independent run. "
        "No cross-coverage ranking, thermochemical correction or activity inference.",
        "publication_ready": False,
        "can_promote_to_success": False,
        "can_promote_to_claim_evidence": False,
        **_export(references, rows, eligible),
    }


def _export(references: JsonDict, rows: list[JsonDict], eligible: list[JsonDict]) -> JsonDict:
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
        "species",
        "counts",
        "blockers",
        "method_conflicts",
        "requested_output_directory",
        "sharing_task_ids",
        "declared_basis_only",
    ]
    if any("initial_site" in row for row in rows):
        fields.extend(("initial_site", "initial_site_type", "initial_slab_atoms_1based"))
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
    groups: dict[tuple[int, int], list[JsonDict]] = defaultdict(list)
    for row in eligible:
        groups[row["isolated_reference_units"], row["adsorbed_faces"]].append(row)
    datasets = []
    unit = "eV/reference unit"
    for (n, faces), group in groups.items():
        datasets.append(
            PlotDataset(
                dataset_id=f"ads-{key}-{n}-{faces}",
                label=f"N={n}, faces={faces}",
                y_unit=unit,
                style=PlotSeriesStyle(marker="circle"),
                source=PlotSource(
                    engine="vasp",
                    data_status="bounded_electronic_energy_review",
                    analysis_input_identity={"references": references},
                    point_sources={str(r["index"]): r for r in group},
                ),
                points=[
                    PlotPoint(
                        point_id=str(r["index"]),
                        x=r["index"],
                        y=r["adsorption_energy_ev_per_reference_unit"],
                    )
                    for r in group
                ],
            )
        )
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
    if with_sites:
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
    doc = ScientificPlot(
        figure_id="adsorption-" + key,
        title=(
            "Adsorption energy by collected task (electronic only)\n"
            f"Clean: {_reference_formula(references['clean_slab'])}  |  "
            f"Ref: {_reference_formula(references['isolated_adsorbate'])}  |  "
            f"Pair: {references['reference_pair_id']}"
        ),
        kind="scatter",
        x_axis=axis,
        y_axis=PlotAxis(label="Mean adsorption energy", unit=unit),
        datasets=datasets,
    )
    doc.style.title_font.size_pt = 14
    if with_sites or short:
        doc.style.tick_font.size_pt = 10 if span > 12 else 12
        doc.style.axis_font.size_pt = 16
    return dict(
        output,
        document=doc.model_dump(mode="json", exclude_none=True),
        figure_identity=doc.identity(),
    )
