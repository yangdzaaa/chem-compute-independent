"""Resolve native adsorption roles before selecting any vasprun.xml projectors."""

from __future__ import annotations

import csv
import hashlib
import io
from collections.abc import Callable
from pathlib import Path
from xml.etree.ElementTree import ParseError

from chem_mcp_shared import JsonDict


def _site_map(path: Path, config: JsonDict) -> tuple[bytes, JsonDict]:
    from servers.vasp_force_identity import candidate_rows

    folder = path.parent / config.get("relaxation_workdir", ".")
    structure = folder / "POSCAR"
    if structure.is_symlink() or not structure.is_file():
        raise ValueError("vasp_site_poscar_missing")
    raw = structure.read_bytes()
    try:
        digest, rows, directed = candidate_rows(path.parent / config["candidate_manifest_path"], raw)
    except (IndexError, TypeError, ValueError, KeyError, AttributeError, ArithmeticError) as exc:
        raise ValueError("vasp_site_candidate_unverified") from exc
    groups = {"adsorbate": [r["poscar_index"] for r in rows if r["role"] == "adsorbate"]}
    if directed:
        groups.update(binding_atom=[directed["binding_index"]], initial_site=directed["substrate_indices"])
    requested = config.get("groups", ["adsorbate"])
    if not all(groups.get(name) for name in requested):
        raise ValueError("vasp_site_directed_placement_required")
    selected = sorted({i for name in requested for i in groups[name]})
    mapping: JsonDict = {
        "scope": "original_builder_roles_not_final_site_classification",
        "atom_identity_map_sha256": digest, "poscar_sha256": hashlib.sha256(raw).hexdigest(),
        "site_atoms": {name: [i + 1 for i in groups[name]] for name in requested},
        "rows": [
            {"atom_1based": i + 1, "element": rows[i]["element"], "source_name": rows[i]["source_name"],
             "source_sha256": rows[i]["source_sha256"], "source_atom_1based": rows[i]["source_atom_index"] + 1}
            for i in selected
        ],
    }
    if directed:
        mapping["builder_site"] = {
            "type": directed["site_type"], "source_sha256": directed["bare_sha256"],
            "slab_atoms_1based": [rows[i]["source_atom_index"] + 1 for i in directed["substrate_indices"]],
        }
    if "relaxation_workdir" not in config:
        return raw, mapping

    # Reuse the existing force-frame and initial atom-order checks. Merely
    # finding a CONTCAR, or matching elements without positions, is insufficient.
    from servers.vasp_recovery import vasp_recovery_advice

    report = vasp_recovery_advice(folder.resolve(), compact=True, include_static_recommendation=True)
    static = report.get("static_recommendation")
    source = report.get("step_review", {}).get("atom_mapping", {})
    if not static or source.get("status") != "initial_rows_matched" or source["poscar_sha256"] != mapping["poscar_sha256"]:
        raise ValueError("vasp_site_relaxation_unverified")
    final = folder / "CONTCAR"
    if final.is_symlink() or not final.is_file():
        raise ValueError("vasp_site_contcar_missing")
    content = final.read_bytes()
    endpoint = hashlib.sha256(content).hexdigest()
    if endpoint != static["arguments"]["expected_structure_sha256"]:
        raise ValueError("vasp_site_contcar_changed")
    mapping["relaxation"] = {
        "contcar_sha256": endpoint,
        "outcar_sha256": report["diagnosis"]["outcar_summary"]["source_sha256"],
        "terminal_iteration": report["diagnosis"]["terminal_geometry_review"]["ionic_iteration"],
    }
    return content, mapping


def _outputs(info: JsonDict, rows: list[JsonDict], mapping: JsonDict) -> JsonDict:
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSource,
        ScientificPlot,
    )

    axis = info["energy_ev"]
    channels = [r for r in rows if r["spin"] != "sum"]
    if len(channels) * len(axis) > 50_000:
        raise ValueError("vasp_dos_total_point_limit")
    # Documents for distinct sites can be overlaid without rewriting their
    # dataset IDs. Label the original slab anchors, not a presumed final site.
    identity = f'{info["source_sha256"]}:{mapping["atom_identity_map_sha256"]}'
    key = hashlib.sha256(identity.encode()).hexdigest()[:20]
    origin = mapping.get("builder_site")
    prefix = f'{origin["type"]} {"+".join(map(str, origin["slab_atoms_1based"]))}' if origin else key[:8]
    spin_control = info.get("nupdown")
    if spin_control:
        value = spin_control.get("value")
        prefix += " [NUPDOWN=" + (str(value) if value is not None else spin_control["status"]) + "]"
    datasets = []
    inputs = {"POSCAR": {"sha256": mapping["poscar_sha256"]}}
    if parent := mapping.get("relaxation"):
        inputs["relaxation.CONTCAR"] = {"sha256": parent["contcar_sha256"]}
        inputs["relaxation.OUTCAR"] = {"sha256": parent["outcar_sha256"]}
    atom_rows = {atom["atom_1based"]: atom for atom in mapping["rows"]}
    for row in channels:
        site = row["site"]
        params = {key: row[key] for key in ("site", "orbital", "spin", "atoms", "species")}
        params.update(
            fermi_ev=info["fermi_ev"], energy_reference="E-E_F",
            atom_identity_map_sha256=mapping["atom_identity_map_sha256"],
            original_rows=[atom_rows[i] for i in row["atoms"]],
        )
        if spin_control:
            params["nupdown"] = spin_control
        if origin:
            params["builder_site"] = origin
        label = " ".join((site, row["orbital"], row["spin"]))
        datasets.append(PlotDataset(
            dataset_id=key + "-" + label.replace(" ", "-"), label=f"{prefix}: {label}",
            x_unit="eV", y_unit="states/eV/cell",
            source=PlotSource(engine="vasp", source_sha256=info["source_sha256"], spectrum_parameters=params,
                              input_identity=inputs,
                              data_note="Original atom groups. Raw spin channels, no mirroring."),
            points=[PlotPoint(x=x, y=y) for x, y in zip(axis, row["density_states_per_ev"], strict=True)],
        ))
    doc = ScientificPlot(
        figure_id="vasp-adsorption-pdos-" + key, title="PDOS of original adsorption groups",
        x_axis=PlotAxis(label="E - E_F", unit="eV"), y_axis=PlotAxis(label="PDOS", unit="states/eV/cell"),
        datasets=datasets,
    )
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["E-E_F (eV)", *(d.label + " (states/eV/cell)" for d in datasets)])
    writer.writerows(zip(axis, *(r["density_states_per_ev"] for r in channels), strict=True))
    return {
        "document": doc.model_dump(mode="json", exclude_none=True), "figure_identity": doc.identity(),
        "csv": stream.getvalue(), "csv_sha256": hashlib.sha256(stream.getvalue().encode()).hexdigest(),
    }


def adsorption_dos(path: Path, arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.electronic_descriptors import site_dos_curves
    from chem_compute_vasp.electronic_sources import structure_check

    config = arguments.get("adsorption")
    if not config or arguments.get("projection") != "adsorption" or arguments.get("elements"):
        raise ValueError("vasp_dos_selection_invalid")
    raw, mapping = _site_map(path, config)
    sample = {"id": "adsorption", "path": path.name, "source_sha256": arguments["source_sha256"].lower(),
              "site_atoms": mapping["site_atoms"]}
    selections = [
        {"site": name, "mapped": True, "orbital": config.get("orbital", "ldos")} for name in sample["site_atoms"]
    ]
    curves: Callable[[Path, JsonDict, JsonDict], tuple[JsonDict, list[JsonDict]]] = site_dos_curves
    match: Callable[[bytes, JsonDict, list[JsonDict]], JsonDict] = structure_check
    try:
        info, rows = curves(path.parent, sample, {"selections": selections})
        for row in rows:
            if row.get("projection_error"):
                raise ValueError(row["projection_error"])
        check = match(raw, info, rows)
        if check["status"] != "matched":
            raise ValueError(check["reason"])
    except (ImportError, IndexError, KeyError, AttributeError, ArithmeticError, RuntimeError, ParseError, AssertionError) as exc:
        raise ValueError("vasp_site_xml_unavailable") from exc
    return {
        "status": "ok", "source_sha256": info["source_sha256"], "fermi_energy_ev": info["fermi_ev"],
        "energy_reference": "E-E_F", "spin_convention": "raw_channels_no_mirroring",
        "site_mapping": mapping, "max_position_delta_ang": check["max_displacement_angstrom"],
        "can_promote_to_success": False, **_outputs(info, rows, mapping),
    }
