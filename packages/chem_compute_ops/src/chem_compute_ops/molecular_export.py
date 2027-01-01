"""Tabular views over a molecular reaction result, preserving the source quantities."""

import json
from collections.abc import Iterable
from typing import Any

from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def is_molecular_rate_prediction(document):
    rates = document.get("rates")
    return (
        document.get("kind") == "prediction"
        and isinstance(document.get("conditions"), dict)
        and isinstance(rates, list)
        and bool(rates)
        and all(isinstance(row, dict) and {"reactant", "product", "ts", "forward_s_inv", "reverse_s_inv"} <= row.keys()
                for row in rates)
    )


def _population_tables(
    groups: list[dict[str, Any]], sources: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep each binding readable beyond Excel's 32,767-character cell limit."""
    spectra = {row["case"]: row for row in sources if type(row.get("case")) is int}
    summaries, populations = [], []
    for i, group in enumerate(groups):
        request = group.get("request")
        spec = request if isinstance(request, dict) else {}
        context = {
            "ensemble": i, "species": group.get("species", spec.get("species")),
            "case_id": spec.get("case_id"), "spectral_case_id": spec.get("spectral_case_id"),
            "temperature_k": group.get("temperature_k"),
        }
        applied = group.get("status") == "available"
        bindings = (group if applied else spec).get("members")
        if not isinstance(bindings, list):
            bindings = []
        for entry in bindings:
            if not isinstance(entry, dict):
                continue
            case = entry.get("case")
            source = spectra.get(case, {}) if type(case) is int else {}
            populations.append({
                **(entry if applied else {"case": case, "conformer": entry.get("conformer")}),
                **context, "status": "used" if applied else "requested_not_applied",
                "source_path": source.get("path"), "reason": group.get("reason"),
            })
        summary = {**group, **context}
        # Preserve the original compact fields for existing small workbooks.
        # The complete source document also remains in Scientific data.
        pointer = {"sheet": "Weighted members", "ensemble": i, "count": len(bindings)}
        if len(json.dumps(group.get("members"))) > 32767:
            summary["members"] = pointer
        if len(json.dumps(request)) > 32767:
            summary["request"] = {**spec, "members": pointer}
        summaries.append(summary)
    return summaries, populations


def _followup_rows(document: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """One line per source, including a parent not listed in this child batch."""
    links = document["followup_review"]
    context = {"analysis_id": document["analysis_id"], "status": links["status"], "reason": links.get("reason"),
               "engine": links.get("engine"), "scientifically_qualified": False}
    if links["status"] != "linked":
        yield context
        return
    for index, (match, member) in enumerate(zip(links["matches"], links["conformers"], strict=True)):
        if links.get("scope") == "combined_optimization_frequency":
            context["scope"] = links["scope"]
        title = member["candidate_id"]
        if title != match["candidate_id"]:
            raise ValueError("followup_export_candidate_mismatch")
        for role in ("optimization", "frequency", "single_point"):
            if role == "frequency" and links.get("scope") in (
                "electronic_energy_only_not_thermochemistry", "combined_optimization_frequency",
            ):
                continue
            if role == "single_point" and role not in member:
                continue
            ref = member if role == "frequency" else member[role]
            evidence = {}
            if role != "optimization":
                output = match["outputs"][role]
                if type(output) is not int or not 1 <= output <= len(document["rows"]):
                    raise ValueError("followup_export_output_mismatch")
                row = document["rows"][output - 1]
                if (ref.get("candidate_id") != title or row.get("status") != "available"
                        or any(ref.get(k) != row["thermal_source"].get(k) for k in (
                            "path", "candidate_id", "expected_sha256", "expected_segment_sha256",
                            "segment_index", "atom_map"))):
                    raise ValueError("followup_export_output_mismatch")
                evidence = {"output": output, "level": row["level"], "energy_hartree": row.get("energy_hartree")}
            yield {
                **ref, **evidence, **context, "role": role, "conformer_index": index,
                "source_candidate_id": ref.get("candidate_id"), "candidate_id": title,
                "degeneracy": member.get("degeneracy"),
            }


def _nmr_sources(row: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    # A manually calibrated spectrum has no separate standard file, but its
    # printed sample shieldings are still available, including in old archives.
    sites = row.get("sample_shieldings")
    if sites is None and row.get("kind") == "nmr":
        sites = [line for line in row.get("sticks", []) if "shielding_ppm" in line]
    for site in sites or []:
        request = row["request"]
        model = {k: request[k] for k in ("method", "basis", "environment", "solvation_model") if k in request}
        yield "sample", {**model, **row, **site, "declared_isotope": request.get("isotope")}
    if "shielding_ppm" in row.get("nmr_reference", {}):
        yield "reference", row["nmr_reference"]


def is_relaxed_scan(document: dict[str, Any]) -> bool:
    return "scan_source" in document or (
        isinstance(document.get("data"), dict) and "relaxed_scan_points" in document["data"]
    )


def molecular_sheets(book, document):
    def table(name: str, columns: list[str], rows: Iterable[dict[str, Any]]) -> None:
        sheet = book.create_sheet(name)
        sheet.append(columns)
        sheet.freeze_panes = "B2"
        for i, key in enumerate(columns, 1):
            cell = sheet.cell(1, i)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="174761")
            sheet.column_dimensions[get_column_letter(i)].width = max(len(key) + 4, 19)
        for row_index, row in enumerate(rows, 2):
            values = []
            for key in columns:
                value = row.get(key)
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                values.append(value)
            sheet.append(values)
            for column_index, value in enumerate(values, 1):
                if isinstance(value, str):
                    sheet.cell(row_index, column_index).data_type = "s"
                elif isinstance(value, float):
                    tiny = name in {"Conformers", "Ensembles", "Weighted members", "Weighted curves", "Population changes"} and (
                        0 < abs(value) < 1e-8
                    )
                    sheet.cell(row_index, column_index).number_format = "0.00000000E+00" if tiny else "0.00000000"
        sheet.auto_filter.ref = sheet.dimensions

    if is_relaxed_scan(document):
        from chem_compute_core.molecular_analysis import trajectory

        view = document if "scan_source" in document else trajectory(document)
        frames = view["frames"]
        table("Scan source",
              ["analysis_id", "engine", "path", "sha256", "segment_index", "segment_sha256", "normal_termination",
               "charge", "multiplicity", "route", "energy_label", "geometry", "reference_origin", "reference_energy_ev",
               "coordinate_atoms", "coordinate_unit", "parser_version", "task_id", "task_analysis_id"],
              [{**view, **view["scan_source"]}])
        table("Scan points",
              ["scan_point", "frame_index", "lowest_sampled", "energy_hartree", "energy_ev",
               "relative_energy_ev", "coordinate"], frames)
        table("Scan constraints",
              ["scan_point", "frame_index", "kind", "printed_atom_indices", "unit", "target", "measured",
               *(["label", "atom_indices", "wrapped_delta_degree", "axis_review"]
                 if view["scan_source"]["engine"] == "gaussian" else [])],
              (dict(scan_point=row["scan_point"], frame_index=row["frame_index"], target=item["value"], **item)
               for row in frames for item in row["constraints"]))
        table("Scan structures",
              ["scan_point", "frame_index", "atom_index", "atomic_number", "x_angstrom", "y_angstrom", "z_angstrom"],
              (dict(scan_point=row["scan_point"], frame_index=row["frame_index"], atom_index=i,
                    atomic_number=view["atomnos"][i], x_angstrom=xyz[0], y_angstrom=xyz[1], z_angstrom=xyz[2])
               for row in frames for i, xyz in enumerate(row["coordinates"])))
        book.active = book["Scan points"]
        return

    def native_components(states: list[dict[str, Any]]) -> None:
        # cclib may rescale restricted coefficients. Keep its native channel
        # indices (0 can also mean restricted), never assign printed MO IDs.
        def entries() -> Iterable[dict[str, Any]]:
            for state in states:
                parts = state.get("etsecs")
                if not isinstance(parts, list):
                    continue
                for i, part in enumerate(parts):
                    row = {"analysis_id": document.get("analysis_id"), "state_index": state.get("index"),
                           "component_index": i, "energy_cm1": state.get("energy_cm1"),
                           "f": state.get("weight", state.get("etoscs")), "etsyms": state.get("etsyms")}
                    if (isinstance(part, list) and len(part) == 3
                            and all(isinstance(mo, list) and len(mo) == 2 for mo in part[:2])):
                        row.update(from_mo_index=part[0][0], from_spin_index=part[0][1],
                                   to_mo_index=part[1][0], to_spin_index=part[1][1],
                                   cclib_coefficient=part[2])
                    else:
                        row["unparsed_etsecs"] = part
                    yield row

        if any(state.get("etsecs") for state in states):
            table("cclib components", ["state_index", "component_index", "energy_cm1", "f", "etsyms",
                  "from_mo_index", "from_spin_index", "to_mo_index", "to_spin_index",
                  "cclib_coefficient", "unparsed_etsecs", "analysis_id"], entries())

    def reaction_terms(runs: list[dict[str, Any]]) -> None:
        entries = []
        for run in runs:
            conditions = run.get("conditions", {})
            for reaction in run.get("reactions", []):
                balance = reaction.get("balance", {})
                for term in balance.get("terms", []):
                    entries.append({
                        **term, "id": run.get("id"), "engine": run.get("engine"), "label": reaction["label"],
                        "reaction_status": reaction["status"], "reason": reaction.get("reason"),
                        **{key: conditions.get(key) for key in
                           ("temperature_k", "reference", "target", "environment", "solvation_model")},
                        **{key: balance.get(key) for key in ("scope", "declared_charge_delta", "declared_atom_count_delta")},
                        "analysis_id": run.get("analysis_id"),
                    })
        if entries:
            table(
                "Reaction terms",
                ["id", "engine", "label", "reaction_status", "reason", "scope", "role", "species",
                 "signed_coefficient", "ensemble_status", "used", "requested", "declared_charge", "declared_atom_counts",
                 "g_hartree", "signed_g_hartree", "h_hartree", "signed_h_hartree",
                 "included_standard_shift_kj_mol", "declared_charge_delta", "declared_atom_count_delta",
                 "temperature_k", "reference", "target", "environment", "solvation_model", "analysis_id"],
                entries,
            )

    def path_table(runs: Iterable[dict[str, Any]]) -> None:
        from chem_compute_core.molecular_irc import irc_witnesses

        records, iterations = [], []
        for run in runs:
            for member in run.get("conformers", []):
                for witness in irc_witnesses(member):
                    record = {**witness, "id": run.get("id"), "analysis_id": run.get("analysis_id"),
                              "temperature_k": run.get("conditions", {}).get("temperature_k")}
                    records.append(record)
                    original = member["irc"]["records"].get(witness["role"], {})
                    for point in original.get("irc_iterations", []):
                        iterations.append({
                            **record, **point, "xyz_path": original["trajectory"]["path"],
                            "xyz_sha256": original["trajectory"]["sha256"],
                        })
        if iterations:
            table(
                "IRC iterations",
                ["id", "species", "index", "role", "match", "status", "iteration", "energy_hartree",
                 "xyz_energy_hartree", "xyz_frame_index", "path_frame_index", "path", "sha256", "segment_index",
                 "segment_sha256", "xyz_path", "xyz_sha256", "ts_path", "ts_sha256", "analysis_id"],
                iterations,
            )
        if records:
            table(
                "IRC",
                ["species", "index", "role", "status", "match", "blockers", "path", "sha256", "atom_map",
                 "rmsd_angstrom", "id", "temperature_k", "analysis_id", "ts_path", "ts_sha256", "ts_segment_index",
                 "segment_index", "segment_sha256", "echoed_candidate_id", "state", "spin_check", "frame_count",
                 "max_rmsd_angstrom", "origin_rmsd_angstrom", "bond_scale", "trajectory", "optimization"],
                records,
            )

    if is_molecular_rate_prediction(document):
        cycle = document.get("cycle", {})
        table(
            "Rate conditions",
            ["analysis_id", "cycle_analysis_id", "case_id", "temperature_k", "method", "basis",
             "environment", "reference", "target", "time_s", "residual_s_inv"],
            [dict(
                document["conditions"], analysis_id=document.get("analysis_id"),
                cycle_analysis_id=cycle.get("analysis_id"), case_id=cycle.get("case_id"),
                time_s=document.get("time_s"), residual_s_inv=document.get("residual_s_inv"),
            )],
        )
        table(
            "Rates",
            ["reactant", "product", "ts", "forward_barrier_ev", "reverse_barrier_ev", "reaction_ev",
             "forward_s_inv", "reverse_s_inv", "reaction_enthalpy_kj_mol",
             "forward_activation_enthalpy_kj_mol", "reverse_activation_enthalpy_kj_mol",
             "reaction_enthalpy_status", "isotope_evidence"],
            document["rates"],
        )
        for row in book["Rates"].iter_rows(min_row=2, min_col=7, max_col=8):
            for cell in row:
                cell.number_format = "0.00000000E+00"
        book.active = book["Rates"]
        return

    if document.get("schema_version") == "chem.compute.molecular-scene.v1":
        source = document.get("source", {})
        if "mode_motion" not in source:
            return
        from chem_compute_core.molecular_analysis import saved_mode_source

        if not saved_mode_source(document):
            return
        motion = source["mode_motion"]
        display = document["frame_index"]
        positions = document["frames"][display]
        selected = set(document.get("atoms", {}).get("selected_atoms", []))
        table("Mode", ["analysis_id", "mode_index", "native_mode_index", "frequency_cm1",
                       "zero_frequency", "frame_index", "amplitude_angstrom", "displacement_convention",
                       "displacement_convention_declared", "normalization", "interpretation", "display_frame_index"],
              [{**source, **motion, "display_frame_index": display}])
        table("Atom motion", ["atom_index", "source_atom_index", "atomic_number", "mass_dalton",
                              "relative_motion", "cartesian_squared_fraction", "dx_angstrom", "dy_angstrom",
                              "dz_angstrom", "selected", "display_x_angstrom", "display_y_angstrom", "display_z_angstrom"],
              ({**atom, **dict(zip(("dx_angstrom", "dy_angstrom", "dz_angstrom"),
                                  atom["positive_displacement_angstrom"], strict=True)),
                "selected": i in selected, **dict(zip(("display_x_angstrom", "display_y_angstrom", "display_z_angstrom"),
                                                     positions[i], strict=True))}
               for i, atom in enumerate(motion["atoms"])))
        table("Mode frames", ["frame_index", "factor", "signed_amplitude_angstrom"],
              (dict(frame_index=i, factor=f, signed_amplitude_angstrom=f * source["amplitude_angstrom"])
               for i, f in enumerate(motion["frame_factors"])))
        return
    if document.get("schema_version") == "molecular.cycles.v1":
        runs = document["runs"]
        if "archive_source" in document:
            table("Archive", ["path", "sha256", "analysis_id", "scope", "selection"], [document["archive_source"]])

        def context(run: dict[str, Any]) -> dict[str, Any]:
            return {"id": run["id"], "temperature_k": run.get("conditions", {}).get("temperature_k"),
                    "analysis_id": run.get("analysis_id")}

        headings = ("method", "basis", "environment", "solvation_model", "reference", "target")
        table(
            "Conditions",
            ["id", "engine", "status", "reason", "conditions", "analysis_id", "temperature_k",
             *headings, "reader", "panel_analysis_id"],
            ({**run, **context(run), **{key: run.get("conditions", {}).get(key) for key in headings},
              "panel_analysis_id": document.get("analysis_id")} for run in runs),
        )
        table(
            "Ensembles",
            ["id", "temperature_k", "species", "status", "used", "requested", "g_hartree",
             "h_hartree", "s_j_mol_k", "enthalpy_status", "missing_weight_upper", "minimum_hartree",
             "relative_partition", "free_energy_bias_upper_kj_mol", "analysis_id",
             "minimum_conformer_index", "weight_scope"],
            ({**row, **context(run), "species": name}
             for run in runs for name, row in run.get("ensembles", {}).items()),
        )
        table(
            "Conformers",
            ["id", "species", "index", "status", "reason", "path", "sha256", "segment_index",
             "rotational_symmetry_number", "expected_rotational_symmetry_number",
             "degeneracy", "printed_g_hartree", "g_hartree", "weight",
             "temperature_k", "observed_temperature_k", "observed_pressure_atm",
             "candidate_id", "requested_candidate_id", "echoed_candidate_id", "optimized_id", "smiles", "atom_map",
             "electronic_hartree", "thermal_correction_hartree", "printed_gibbs_correction_hartree",
             "printed_h_hartree", "printed_enthalpy_correction_hartree", "h_hartree", "enthalpy_reason",
             "standard_shift_hartree", "electronic_shift_hartree", "qh_shift_hartree", "bsse_hartree",
             "external_rotor", "integrated_rotor", "lower_bound_kj_mol", "imaginary_cm1", "expected_mode_count",
             "spin_check", "state", "route", "optimization", "single_point", "single_point_rmsd_angstrom",
             "energy_scope", "layer_model", "segment", "analysis_id", "stationary_identity",
             "irc_mode_source", "irc_mode_alignment", "vibration_request",
             "task_id", "task_analysis_id", "calculation_id", "requested_tasks", "route_corrections", "thermal_block",
             "reference_conformer_index", "relative_g_kj_mol",
             "duplicate_of_conformer_index", "duplicate_rmsd_angstrom", "duplicate_atom_map",
             *(["followup_summary"] if any("followup_summary" in row for run in runs
                                          for row in run.get("conformers", [])) else [])],
            ({**row, **context(run)} for run in runs for row in run.get("conformers", [])),
        )
        table(
            "Cycles",
            [
                "id",
                "label",
                "status",
                "reason",
                "observable_reason",
                "stoichiometry",
                "cycle_energy_kj_mol",
                "species_sigma_kj_mol",
                "pka",
                "species_sigma_pka",
                "combined_sigma_pka",
                "reduction_potential_v",
                "species_sigma_v",
                "combined_sigma_v",
                "reference_sigma_ev",
                "reference",
                "reference_conditions",
                "reference_label",
                "reference_value",
                "analysis_ids",
                "temperature_k", "reactants", "products", "ts", "delta_g_kj_mol", "delta_h_kj_mol",
                "forward_barrier_kj_mol", "reverse_barrier_kj_mol", "kind", "participants", "analysis_id",
                "solvation_keywords_by_species", "declared_reaction", "electrons", "protons", "ph",
                "reference_ph", "reference_mode", "delta_delta_g_ev", "cycle_delta_g_ev",
                "included_standard_shift_kj_mol", "irc_sides",
            ],
            ({**r, **context(run)} for run in runs for r in run.get("reactions", [])),
        )
        table(
            "Closure",
            ["id", "terms", "status", "reason", "residual_kj_mol", "residual_h_kj_mol",
             "residual_s_j_mol_k", "scope"],
            ({"id": run["id"], **r} for run in runs for r in run.get("closures", [])),
        )
        table(
            "Comparisons",
            ["left", "right", "status", "reason", "right_minus_left_kj_mol", "kind",
             "forward_barrier_shift_kj_mol", "reverse_barrier_shift_kj_mol", "single_point_model", "analysis_ids",
             "barrier_comparison_reason", "skipped_barriers"],
            document["comparisons"],
        )
        if any(item.get("population_changes") for item in document["comparisons"]):
            table(
                "Population changes",
                ["left", "right", "species", "left_temperature_k", "right_temperature_k", "left_index",
                 "right_index", "degeneracy", "left_weight", "right_weight", "right_minus_left_percentage_points",
                 "kind", "reference_left_index", "reference_right_index", "left_relative_g_kj_mol",
                 "right_relative_g_same_reference_kj_mol", "stationary_identity", "analysis_ids",
                 *(["reference_rule", "reference_stationary_identity", "right_minus_left_relative_g_kj_mol",
                 "left_standard_shift_kj_mol", "right_standard_shift_kj_mol",
                 "left_relative_electronic_kj_mol", "right_relative_electronic_kj_mol",
                 "left_relative_thermal_kj_mol", "right_relative_thermal_kj_mol",
                 "left_relative_qh_kj_mol", "right_relative_qh_kj_mol"]
                   if any("reference_rule" in change for group in document["comparisons"]
                          for change in group.get("population_changes", [])) else [])],
                ({**item, **row} for item in document["comparisons"] for row in item.get("population_changes", [])),
            )
        reaction_terms(runs)
        path_table(runs)
        book.active = book["Cycles"] if book["Cycles"].max_row > 1 else book["Conditions"]
        if runs and all(run.get("conditions", {}).get("ensemble_only") for run in runs):
            book.active = book["Conformers"]
        return
    if document.get("schema_version") == "molecular.crosscheck.v1":
        rows = document["rows"]
        table(
            "Sources",
            ["case", "path", "sha256", "status", "reason", "wavefunction_state", "geometry", "parameters"],
            ({**r, "parameters": document["parameters"]["sources"][r["case"]]} for r in rows),
        )
        table(
            "Checks",
            [
                "case",
                "family",
                "status",
                "reason",
                "method",
                "total_e",
                "norms",
                "grid_points",
                "mapping",
                "unit",
                "analysis_id",
                "artifacts",
            ],
            ({"case": r["case"], **c} for r in rows for c in r.get("checks", [])),
        )
        table(
            "Charges",
            ["case", "sourceIndex", "element", "value_e"],
            (
                {"case": r["case"], **a, "value_e": a["value"]}
                for r in rows
                for c in r.get("checks", [])
                for a in c.get("atoms", [])
            ),
        )
        if comparisons := document.get("charge_comparisons"):
            table(
                "Charge comparisons",
                [
                    "comparison",
                    "status",
                    "reason",
                    "method",
                    "source_sha256",
                    "analysis_ids",
                    "delta_e",
                    "geometry_rmsd_angstrom",
                    "request",
                ],
                ({"comparison": i, **row} for i, row in enumerate(comparisons)),
            )
            table(
                "Charge differences",
                [
                    "comparison",
                    "left_atom",
                    "right_atom",
                    "element",
                    "left_e",
                    "right_e",
                    "delta_e",
                ],
                (
                    {"comparison": i, **atom}
                    for i, row in enumerate(comparisons)
                    for atom in row.get("atoms", [])
                ),
            )
        return
    if document.get("schema_version") == "molecular.spectra.v1":
        rows = document["rows"]
        if document.get("archive_source", {}).get("scope") in (
            "saved_nmr_only_not_reparsed", "saved_vibration_only_not_reparsed",
        ):
            table("Archive", ["path", "sha256", "analysis_id", "scope", "selection"], [document["archive_source"]])
            rows = [{**row, "archive_source": document["archive_source"]} for row in rows]
        table(
            "Spectra",
            [
                "case",
                "kind",
                "status",
                "reason",
                "engine",
                "path",
                "sha256",
                "segment",
                "route",
                "reader",
                "historical_segment",
                "sample_index",
                "sample_count",
                "sample_start_line",
                "sample_end_line",
                "x_unit",
                "y_unit",
                "fwhm_unit",
                "wavelength_view",
                "normalization_divisor",
                "parameters",
                "request",
                "omitted",
                "missing_roots",
                "unexpected_roots",
                "observed_stick_count",
                "processing_id",
                *(["archive_source"] if "archive_source" in document else []),
                *(["nmr_followup"] if any("nmr_followup" in row for row in rows) else []),
                *(["task_id", "task_analysis_id", "calculation_id"]
                  if any("task_id" in row for row in rows) else []),
            ],
            rows,
        )
        if trace := document.get("experimental_trace"):
            table("Experimental source", ["status", "reason", "path", "sha256", "label", "x_unit", "y_unit",
                                         "convention", "normalization_divisor", "scope", "reading_id",
                                         "reading_origin", "archive_source"],
                  [{**trace, **trace.get("source", {})}])
            if trace["status"] == "available":
                table("Absorbance", ["row", "observed_x", "observed_x_unit", "absorbance", "display_x",
                                     "display_x_unit", "relative_y", "reading_id"],
                      (dict(row=raw["row"], observed_x=raw["x"], observed_x_unit=trace["source"]["x_unit"],
                            absorbance=raw["absorbance"], display_x=point["x"], display_x_unit=trace["x_unit"],
                            relative_y=point["y"], reading_id=trace["reading_id"])
                       for raw, point in zip(trace["readings"], trace["points"], strict=True)))
        if any("orbital_components" in line for row in rows for line in row.get("sticks", [])):
            table(
                "UV components",
                ["case", "engine", "root", "from_orbital", "direction", "to_orbital", "coefficient",
                 "printed_weight", "sample_line", "file_line", "path", "sha256", "segment", "sample_index"],
                ({**row, "root": line["root"], **part,
                  "file_line": row["sample_start_line"] + part["sample_line"] - 1}
                 for row in rows for line in row.get("sticks", []) for part in line.get("orbital_components", [])),
            )
        if any("sample_shieldings" in row or (row.get("kind") == "nmr" and row.get("sticks")) for row in rows):
            table(
                "NMR shielding",
                ["case", "role", "element", "atom_index", "shielding_ppm",
                 "shielding_anisotropy_ppm", "shielding_principal_ppm", "declared_isotope",
                 "name", "path", "sha256", "segment", "sample_index", "route", "method", "basis",
                 "environment", "solvation_model", "task_id", "task_analysis_id", "calculation_id",
                 "sample_environment_checked", "manual_reference_environment", "status", "reason"],
                ({"case": row["case"], "role": role, **info}
                 for row in rows for role, info in _nmr_sources(row)),
            )
        for title, key, cols in [
            (
                "Sticks",
                "sticks",
                [
                    "index",
                    "x",
                    "weight",
                    "mode_index",
                    "frequency_cm1",
                    "activity_angstrom4_dalton",
                    "depolarization_ratio",
                    "root",
                    "initial_state",
                    "multiplicity",
                    "strength_evidence",
                    "energy_ev",
                    "energy_cm1",
                    "printed_wavenumber_cm1",
                    "wavelength_nm",
                    "symmetry",
                    "configuration",
                    *(["component_status"] if any("component_status" in line for row in rows for line in row.get("sticks", [])) else []),
                    "previous_candidate_root",
                    "previous_case",
                    "atom_index",
                    *(["optimization_atom_index"] if any("nmr_followup" in row for row in rows) else []),
                    "element",
                    "shielding_ppm",
                    "shielding_anisotropy_ppm",
                    "shielding_principal_ppm",
                    "experimental",
                    "residual",
                    "reference_ppm",
                    "g_iso",
                    "native_links",
                    "g_principal",
                    "hyperfine_couplings",
                    "direction",
                    "g_effective",
                    "microwave_ghz",
                    "model",
                ],
            ),
            ("Curves", "points", ["x", "y"]),
        ]:
            table(
                title,
                ["case", *cols],
                ({"case": r["case"], **v} for r in rows for v in r.get(key, [])),
            )
        if comparisons := document.get("comparisons"):
            table(
                "Alignments",
                [
                    "comparison",
                    "status",
                    "reason",
                    "left",
                    "right",
                    "kind",
                    "x_unit",
                    "source_hashes",
                    "processing_ids",
                    "assignment_evidence",
                    "unpaired_left",
                    "unpaired_right",
                    "request",
                ],
                ({"comparison": i, **row} for i, row in enumerate(comparisons)),
            )
            table(
                "Aligned lines",
                [
                    "comparison",
                    "left_index",
                    "right_index",
                    "left_x",
                    "right_x",
                    "delta_x",
                    "within_limit",
                    *(["left_scale_factor", "right_scale_factor", "left_frequency_cm1", "right_frequency_cm1",
                       "delta_frequency_cm1", "left_intensity_km_mol", "right_intensity_km_mol",
                       "delta_intensity_km_mol"] if any(row.get("kind") == "ir" for row in comparisons) else []),
                    *(["left_atom_index", "right_atom_index", "element", "isotope", "left_shielding_ppm",
                       "right_shielding_ppm", "left_reference_ppm", "right_reference_ppm",
                       "delta_shielding_ppm", "delta_reference_ppm", "delta_chemical_shift_ppm"]
                      if any(row.get("kind") == "nmr" for row in comparisons) else []),
                    *(["left_root", "right_root", "delta_energy_ev", "delta_calculated_wavelength_nm",
                       "delta_oscillator_strength"] if any(row.get("kind") == "uv_vis" for row in comparisons) else []),
                ],
                (
                    {"comparison": i, **line}
                    for i, row in enumerate(comparisons)
                    for line in row.get("lines", [])
                ),
            )
        if weighted := document.get("weighted"):
            summaries, members = _population_tables(weighted, rows)
            exchange = [(i, group) for i, group in enumerate(weighted) if group.get("nmr_exchange") == "fast"]
            if exchange:
                table(
                    "NMR averages",
                    ["ensemble", "species", "temperature_k", "isotope", "atom_index", "site_index_basis",
                     "shielding_ppm", "reference_name", "reference_ppm", "chemical_shift_ppm",
                     "experimental", "calculated_minus_experimental_ppm", "calibration", "ensemble_analysis_id"],
                    ({"ensemble": i, **group, **line, "calculated_minus_experimental_ppm": line.get("residual")}
                     for i, group in exchange for line in group["sticks"]),
                )
                table(
                    "NMR contributions",
                    ["ensemble", "isotope", "atom_index", "conformer", "case", "nmr_atom_index",
                     "optimization_atom_index", "weight", "shielding_ppm", "chemical_shift_ppm"],
                    ({"ensemble": i, "isotope": line["isotope"], "atom_index": line["atom_index"], **part}
                     for i, group in exchange for line in group["sticks"] for part in line["contributions"]),
                )
            table(
                "Weighted spectra",
                ["ensemble", "species", "status", "reason", "reaction_sha256", "ensemble_analysis_id",
                 "spectral_ensemble_analysis_id",
                 "temperature_k", "kind", "x_unit", "y_unit", "members", "request", "case_id", "spectral_case_id",
                 "spectral_case_temperature_k", "route_conflict"],
                summaries,
            )
            table(
                "Weighted members",
                ["ensemble", "species", "case_id", "spectral_case_id", "temperature_k", "status", "reason",
                 "conformer", "thermal_candidate_id", "source_candidate_id", "degeneracy", "g_hartree", "weight",
                 "thermal_path", "thermal_sha256",
                 "thermal_segment_index", "case", "source_path", "source_sha256", "segment_index", "processing_id",
                 *(["mapping_source", "graph_to_nmr", "frequency_atom_map", "optimization", "nmr_followup",
                    "rmsd_angstrom", "max_rmsd_angstrom"] if exchange else []),
                 "source_conformer", "stationary_identity"],
                members,
            )
            maxima = document.get("experimental_trace", {}).get("weighted_maxima")
            table(
                "Weighted curves",
                ["ensemble", "x", "y", *(["y_unit", "normalization_divisor", "relative_y"] if maxima else [])],
                ({"ensemble": i, **point, **({"y_unit": row["y_unit"], "normalization_divisor": maxima[i],
                                              "relative_y": point["y"] / maxima[i]} if maxima else {})}
                 for i, row in enumerate(weighted) for point in row.get("points", [])),
            )
        return
    if document.get("schema_version") == "molecular.native.v1":
        data = document["result"]
        table(
            "Native",
            [
                "family",
                "source_sha256",
                "analysis_id",
                "binary_sha256",
                "settings_sha256",
                "scientific_qualification_passed",
            ],
            [document],
        )
        table("Artifacts", ["path", "sha256", "bytes"], document.get("artifacts", []))
        if document["family"] == "wavefunction" and "bonds" in data:
            table(
                "Bonds",
                ["sourceIndex1", "sourceIndex2", "value", "unit", "method"],
                ({**b, "unit": data["unit"], "method": data["method"]} for b in data["bonds"]),
            )
        elif document["family"] == "wavefunction" and "atoms" in data:
            table(
                "Charges",
                ["sourceIndex", "element", "value", "unit", "method"],
                ({**a, "unit": data["unit"], "method": data["method"]} for a in data["atoms"]),
            )
        elif document["family"] == "orbitals":
            table(
                "Orbitals",
                ["id", "spin", "occupation", "energyHartree", "grid"],
                ({**o["orbital"], "grid": o["grid"]} for o in data),
            )
        elif document["family"] == "reactivity":
            table(
                "Fukui",
                ["sourceIndex", "element", "fPlus", "fMinus", "fZero", "dual"],
                data["atoms"],
            )
            table(
                "Approximation", ["approximation", "partition", "capabilities", "notices"], [data]
            )
        elif document["family"] == "surface":
            table(
                "Extrema",
                [
                    "function",
                    "regionId",
                    "type",
                    "value",
                    "valueUnit",
                    "x",
                    "y",
                    "z",
                    "coordinateUnit",
                ],
                (
                    {**r, **dict(zip(("x", "y", "z"), r["position"], strict=True))}
                    for r in data["extrema"]
                ),
            )
        elif document["family"] == "interaction":
            table("Fields", ["method", "quality", "fragments", "integrals"], [data])
        return
    if "points" in document and "processing_id" in document:
        table("Spectrum", ["x", "y"], document["points"])
        extras = [key for key in ("etsyms", "etsecs_status", "etsyms_status", "vibration_request", "vibration_unavailable")
                  if any(key in line for line in document["sticks"])]
        table("Sticks", ["index", "x", "weight", "frequency_cm1", "energy_ev", "mode_index",
                         "activity_angstrom4_dalton", "depolarization_ratio", "root", "energy_cm1",
                         "printed_wavenumber_cm1", "wavelength_nm", "symmetry", "configuration", *extras], document["sticks"])
        native_components(document["sticks"])
        table("Omitted", ["index", "mode_index", "frequency_cm1", "reason"], document.get("omitted", []))
        table(
            "Processing",
            ["key", "value"],
            (
                {"key": k, "value": document[k]}
                for k in (
                    "x_unit",
                    "y_unit",
                    "fwhm_unit",
                    "engine",
                    "source",
                    "stick_unit",
                    "wavelength_view",
                    "normalization_divisor",
                    "parameters",
                    "processing_id",
                    "analysis_id",
                )
                if k in document
            ),
        )
        return
    if document.get("schema_version") == "molecular.summary.v1":
        from .molecular_summaries import compact_evidence

        output_rows = []
        reviews = []
        imaginary_modes = []
        differences = {item["output"]: item for item in document.get("optimization_comparisons", [])}
        geometry_matches = {
            item["output"]: {**item, "rmsd_threshold_angstrom": group["rmsd_threshold_angstrom"],
                             "symmetry_aware": group["symmetry_aware"]}
            for group in document.get("geometry_review", {}).values()
            for item in group.get("matches", [])
        }
        atoms = []
        modes = []
        scan_points = []
        failures: list[dict[str, Any]] = []
        notices = []
        for index, row in enumerate(document["rows"], 1):
            evidence = row.get("evidence", {})
            printed = row.get("printed_electronic", {})
            selected = row.get("segment", row.get("segment_index", row.get("progress", {}).get("segment")))
            if failure := row.get("failure_evidence"):
                actions = {}
                for key in ("prior_segments_request", "prior_optimization"):
                    action = row.get("optimization", {}).get(key)
                    if action and len(json.dumps(action, ensure_ascii=False)) > 32767:
                        action = {"sheet": "Scientific data", "output": index}
                    actions[key] = action
                for item in failure.get("scheduler_notices", []):
                    notices.append(dict(output=index, path=row["path"], segment=failure["segment"],
                                        truncated=failure.get("scheduler_notices_truncated", False), **item))
                for symptom in failure["symptoms"] or [{}]:
                    failures.append({
                        **{k: row.get(k) for k in ("engine", "path", "sha256", "manifest_sha256", "task_id")},
                        **failure, "output": index, "code": symptom.get("code"), "marker": symptom.get("marker"),
                        "marker_byte": symptom.get("start_byte"), "marker_line": symptom.get("line"), **actions,
                    })
            output_rows.append(dict(
                row, output=index, segment=selected, evidence=compact_evidence(evidence) or None,
                composite_thermochemistry=printed.get("composite_totals", {}).get(row.get("level")),
                correlated_energy_evidence=printed.get("energy_evidence") or (
                    {"label": printed["correlated_total_labels"][row["level"]], "method": row["level"]}
                    if row.get("level") in printed.get("correlated_total_labels", {}) else None
                ),
            ))
            if review := row.get("optimization"):
                proposal = review.get("followup_request")
                if proposal and len(json.dumps(proposal, ensure_ascii=False)) > 32767:
                    proposal = {"sheet": "Scientific data", "output": index}
                reviews.append({
                    **row, **review, **differences.get(index, {}), **geometry_matches.get(index, {}), "output": index,
                    "segment": selected, "energy_status": row["status"], "input_candidate_id": row.get("echoed_candidate_id"),
                    "optimized_candidate_id": review.get("candidate_id"),
                    "segment_sha256": row.get("reviewed_segment", {}).get("sha256"),
                    "followup_request": proposal, "analysis_id": document.get("analysis_id"),
                    **{"expected_" + key: value for key, value in review.get("expected", {}).items()},
                })
            geometry = evidence.get("geometry", {})
            masses = geometry.get("isotope_masses_amu", [])
            for atom, (number, coordinates) in enumerate(
                zip(geometry.get("atomnos", []), geometry.get("coordinates_angstrom", []), strict=True), 1
            ):
                x, y, z = coordinates
                atoms.append(dict(
                    output=index, atom=atom, atomic_number=number,
                    x_angstrom=x, y_angstrom=y, z_angstrom=z,
                    mass_amu=masses[atom - 1] if atom <= len(masses) else None,
                ))
            if "imaginary_review" in row:
                report = row["imaginary_review"]
                for mode in report["modes"] or [{}]:
                    imaginary_modes.append({
                        **{k: row.get(k) for k in ("engine", "path", "segment", "sha256", "task_id", "task_analysis_id")},
                        "output": index, "negative_count": report.get("negative_count"),
                        "status": report["status"], "reason": report.get("reason"),
                        "recovery": report.get("recovery"), **mode,
                    })
            vibration = evidence.get("vibrations", {})
            native_indices = vibration.get("mode_indices", [])
            strengths = vibration.get("ir_intensities_km_mol", [])
            for i, frequency in enumerate(vibration.get("frequencies_cm1", [])):
                modes.append(dict(
                    output=index, mode=i + 1, native_index=native_indices[i] if i < len(native_indices) else None,
                    frequency_cm1=frequency, ir_intensity_km_mol=strengths[i] if i < len(strengths) else None,
                ))
            for table_index, scan in enumerate(evidence.get("scan", {}).get("tables", []), 1):
                scan_points.extend(
                    dict(point, output=index, table=table_index, format=scan["format"],
                         offset_hartree=scan["offset_hartree"],
                         coordinate_labels=scan.get("coordinate_labels"))
                    for point in scan["points"]
                )
        table(
            "Outputs",
            [
                "output",
                "batch_index",
                "row_id",
                "row_revision",
                "changed",
                "engine",
                "path",
                "candidate_id",
                "segment",
                "level",
                "energy_hartree",
                "energy_selection",
                "correlated_energy_evidence",
                "composite_thermochemistry",
                "status",
                "reason",
                "sha256",
                "reader",
                "manifest_sha256",
                "reviewed_segment",
                "evidence",
                "task_id",
                "task_analysis_id",
                "calculation_id",
                *(["route"] if any(row.get("route") for row in output_rows) else []),
                *(["observed_energy_hartree"] if any("observed_energy_hartree" in row for row in output_rows) else []),
            ],
            output_rows,
        )
        if "followup_review" in document:
            table(
                "Followup links",
                ["status", "reason", "engine", "conformer_index", "candidate_id", "degeneracy",
                 "role", "output", "path", "segment_index", "source_candidate_id", "atom_map",
                 "max_rmsd_angstrom", "level", "energy_hartree", "expected_sha256", "expected_segment_sha256",
                 "task_id", "task_analysis_id", "calculation_id", "scientifically_qualified", "analysis_id",
                 *(["scope"] if document["followup_review"].get("scope") == "combined_optimization_frequency" else [])],
                _followup_rows(document),
            )
            if inventory := document["followup_review"].get("single_point_inventory"):
                table(
                    "Single point inventory",
                    ["candidate_id", "frequency_output", "frequency_path", "frequency_sha256",
                     "frequency_segment", "frequency_level", "frequency_energy_hartree",
                     "single_point_output", "status", "reason", "task_id", "task_analysis_id", "calculation_id",
                     "path", "level", "segment", "sha256", "energy_hartree", "energy_selection",
                     "max_rmsd_angstrom", "rmsd_angstrom",
                     *(["imaginary_cm1"] if any("imaginary_cm1" in item for item in inventory) else [])],
                    inventory,
                )
        if reviews:
            table(
                "Optimization review",
                ["output", "batch_index", "task_id", "engine", "path", "segment", "level",
                 "energy_status", "energy_hartree", "convergence", "status", "reason",
                 "expected_charge", "charge", "expected_multiplicity", "multiplicity", "expected_spin_tolerance",
                 "spin_check", "expected_smiles", "expected_electronic_model", "relative_electronic_kj_mol",
                 "reference_output", "same_geometry_as_output", "input_candidate_id", "optimized_candidate_id",
                 *(["representative_output", "rmsd_to_representative_angstrom", "matching_atom_map",
                    "rmsd_threshold_angstrom", "symmetry_aware"] if geometry_matches else []),
                 "sha256", "segment_sha256", "reader", "calculation_id", "task_analysis_id", "analysis_id",
                 "followup_request"],
                reviews,
            )
        if atoms:
            table("Geometry", ["output", "atom", "atomic_number", "x_angstrom", "y_angstrom", "z_angstrom", "mass_amu"], atoms)
        if imaginary_modes:
            table(
                "Imaginary review",
                ["output", "engine", "path", "segment", "negative_count", "frequency_index", "native_index",
                 "frequency_cm1", "status", "reason", "recovery", "leading_atoms", "vibration_request",
                 "task_id", "task_analysis_id", "sha256"],
                imaginary_modes,
            )
        if modes:
            table("Vibrations", ["output", "mode", "native_index", "frequency_cm1", "ir_intensity_km_mol"], modes)
        if scan_points:
            table(
                "Scan points",
                ["output", "table", "format", "point", "coordinate_labels", "coordinates", "converged",
                 "raw_hartree", "offset_hartree", "energy_hartree"],
                scan_points,
            )
        if notices:
            table("Scheduler notices", ["output", "path", "segment", "job_or_step", "code", "start_byte",
                                        "line", "task_binding", "truncated"], notices)
        if failures:
            table(
                "Failure evidence",
                ["output", "engine", "path", "segment", "historical", "start_byte", "requested_steps",
                 "termination", "reported_module", "termination_byte", "termination_line", "normal_termination_byte",
                 "normal_termination_line", "code", "marker", "marker_byte", "marker_line",
                 "sha256", "manifest_sha256", "task_id", "prior_segments_request", "prior_optimization"],
                failures,
            )
        table(
            "Progress",
            [
                "path",
                "segment",
                "termination",
                "reason",
                "energy_count",
                "energy_trend_hartree",
                "frequency_count",
                "imaginary_count",
                "scan_energy_count",
                "scan_point",
                "scan_failure",
                "scan_expected",
                "scan_completed_count",
                "last_confirmed_scan_point",
                "irc_forward_point",
                "irc_reverse_point",
                "irc_point",
                "latest_complete_step",
                "max_force_ratio_trend",
                "max_gradient_ratio_trend",
                "delta",
                "partial_bytes",
                "scientifically_qualified",
                "io",
                "output",
                "selected_segment",
                "progress_scope",
            ],
            ({**row, **row.get("progress", {}), "reason": row.get("progress", {}).get("reason"),
              "selected_segment": row.get("segment")} for row in output_rows),
        )
        pairs = []
        for row in document["rows"]:
            data = row.get("printed_electronic", {})
            for method, records in [
                ("Mayer", data.get("mayer", {}).get("pairs", [])),
                ("Wiberg", data.get("wiberg", [])),
                ("NPA", data.get("npa", [])),
            ]:
                pairs.extend({"path": row["path"], "method": method, **value} for value in records)
        if pairs:
            table(
                "Population",
                ["path", "method", "atoms", "order", "atom_index", "element", "charge_e"],
                pairs,
            )
        book.active = book["Outputs"]
        return
    if "channels" in document:
        table(
            "Orbitals",
            ["spin", "index", "energy_ev", "occupation", "occupied", "analysis_id"],
            (
                dict(
                    **orbital,
                    energy_ev=orbital["energy"],
                    spin=channel["spin"],
                    analysis_id=document["analysis_id"],
                )
                for channel in document["channels"]
                for orbital in channel.get("orbitals", [])
            ),
        )
        return
    if "excited_states" in document:
        if document["excited_states"]:
            table(
                "Excitations",
                ["root", "energy_cm1", "energy_ev", "wavelength_nm", "etoscs", "etsyms",
                 "index", "etsecs_status", "etsyms_status"],
                document["excited_states"],
            )
            native_components(document["excited_states"])
        if document.get("chemical_shifts"):
            table(
                "NMR",
                ["atom_index", "element", "reference_ppm", "shielding_ppm", "shift_ppm"],
                document["chemical_shifts"],
            )
        modes = document.get("vibrations", {})
        if modes.get("vibfreqs"):
            table(
                "Modes",
                ["index", "frequency_cm1", "ir_km_mol", "raman_A4_amu"],
                (
                    {
                        "index": i,
                        "frequency_cm1": value,
                        **{
                            label: modes[field][i]
                            for field, label in [
                                ("vibirs", "ir_km_mol"),
                                ("vibramans", "raman_A4_amu"),
                            ]
                            if i < len(modes.get(field, []))
                        },
                    }
                    for i, value in enumerate(modes["vibfreqs"])
                ),
            )
        return
    table(
        "Reactions",
        [
            "label",
            "status",
            "reactants",
            "products",
            "ts",
            "delta_g_kj_mol",
            "delta_h_kj_mol",
            "observable_reason",
            "forward_barrier_kj_mol",
            "reverse_barrier_kj_mol",
            "kind",
            "participants",
            "pka",
            "reduction_potential_v",
            "reference_label",
            "reference_value",
            "ph",
            "reference_ph",
            "delta_delta_g_ev",
            "reference_mode",
            "reference_sigma_ev",
            "combined_sigma_v",
            "combined_sigma_pka",
            "reference",
            "cycle_delta_g_ev",
            "electrons",
            "protons",
            "analysis_ids",
            "reason",
            "solvation_keywords_by_species", "declared_reaction", "reference_conditions", "included_standard_shift_kj_mol", "irc_sides",
        ],
        document["reactions"],
    )
    table(
        "Ensembles",
        [
            "species",
            "status",
            "used",
            "requested",
            "g_hartree",
            "h_hartree",
            "s_j_mol_k",
            "enthalpy_status",
            "minimum_hartree",
            "relative_partition",
            "missing_weight_upper",
            "free_energy_bias_upper_kj_mol",
            "minimum_conformer_index",
            "weight_scope",
        ],
        ({"species": key, **row} for key, row in document["ensembles"].items()),
    )
    rows = document["conformers"]
    table(
        "Conformers",
        [
            "species",
            "index",
            "status",
            "reason",
            "weight",
            "degeneracy",
            "g_hartree",
            "electronic_hartree",
            "printed_g_hartree",
            "printed_h_hartree",
            "h_hartree",
            "enthalpy_reason",
            "thermal_correction_hartree",
            "printed_gibbs_correction_hartree",
            "standard_shift_hartree",
            "observed_pressure_atm",
            "observed_temperature_k",
            "rotational_symmetry_number",
            "expected_rotational_symmetry_number",
            "qh_shift_hartree",
            "external_rotor",
            "integrated_rotor",
            "scan_max_step_deg",
            "scan_closure_kj_mol",
            "bsse_hartree",
            "imaginary_cm1",
            "imaginary_modes",
            "irc_mode_alignment",
            "vibration_request",
            "isotope_masses_amu",
            "expected_mode_count",
            "spin_check",
            "lower_bound_kj_mol",
            "smiles",
            "atom_map",
            "candidate_id",
            "optimized_id",
            "energy_scope",
            "layer_model",
            "single_point",
            "optimization",
            "single_point_rmsd_angstrom",
            "electronic_shift_hartree",
            "path",
            "segment_index",
            "segment",
            "sha256",
            "route",
            "state",
            "requested_candidate_id",
            "echoed_candidate_id",
            "stationary_identity",
            "irc_mode_source",
            "task_id", "task_analysis_id", "calculation_id", "requested_tasks", "route_corrections", "thermal_block",
            "reference_conformer_index",
            "relative_g_kj_mol",
            "duplicate_of_conformer_index",
            "duplicate_rmsd_angstrom",
            "duplicate_atom_map",
            "temperature_k",
            *(["followup_summary"] if any("followup_summary" in row for row in rows) else []),
        ],
        ({**row, "temperature_k": document["conditions"].get("temperature_k")} for row in rows),
    )
    table(
        "Conditions",
        ["key", "value"],
        (
            {"key": k, "value": v}
            for k, v in {
                **document["conditions"],
                **{
                    k: document[k]
                    for k in (
                        "status",
                        "engine",
                        "reader",
                        "analysis_id",
                        "scientifically_qualified",
                    )
                },
            }.items()
        ),
    )
    reaction_terms([document])
    path_table([document])
    fragments = []
    for row in rows:
        key = {"species": row["species"], "index": row["index"]}
        report = row.get("fragments", {})
        for quantity in (
            "interaction_raw",
            "interaction_cp",
            "deformation",
            "binding_raw",
            "binding_cp",
            "bsse",
        ):
            if quantity in report:
                fragments.append({**key, "quantity": quantity, **report[quantity]})
    if fragments:
        table(
            "Fragments",
            ["species", "index", "quantity", "hartree", "kj_mol", "kcal_mol", "eV"],
            fragments,
        )
    book.active = book["Conformers"] if document["conditions"].get("ensemble_only") else book["Reactions"]
