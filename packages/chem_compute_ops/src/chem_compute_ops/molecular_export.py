"""Tabular views over a molecular reaction result, preserving the source quantities."""

import json

from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def reaction_sheets(book, document):
    def table(name, columns, rows):
        sheet = book.create_sheet(name)
        sheet.append(columns)
        sheet.freeze_panes = "B2"
        for i, key in enumerate(columns, 1):
            cell = sheet.cell(1, i)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="174761")
            sheet.column_dimensions[get_column_letter(i)].width = max(len(key) + 4, 19)
        for row in rows:
            values = []
            for key in columns:
                value = row.get(key)
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False)
                values.append(value)
            sheet.append(values)
            for cell in sheet[sheet.max_row]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                elif isinstance(cell.value, float):
                    cell.number_format = "0.00000000"
        sheet.auto_filter.ref = sheet.dimensions

    table(
        "Reactions",
        [
            "label",
            "status",
            "reactants",
            "products",
            "ts",
            "delta_g_kj_mol",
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
            "reason",
        ],
        document["reactions"],
    )
    table(
        "Ensembles",
        ["species", "status", "used", "requested", "g_hartree"],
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
            "thermal_correction_hartree",
            "standard_shift_hartree",
            "qh_shift_hartree",
            "bsse_hartree",
            "imaginary_cm1",
            "path",
            "segment_index",
            "sha256",
            "route",
            "state",
        ],
        rows,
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
    paths = []
    fragments = []
    for row in rows:
        key = {"species": row["species"], "index": row["index"]}
        irc = row.get("irc", {})
        for role, rec in irc.get("records", {}).items():
            paths.append(
                {
                    **key,
                    "role": role,
                    "match": irc.get("assignment", {}).get(role),
                    "status": irc["status"],
                    "blockers": irc["blockers"],
                    **rec,
                }
            )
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
    if paths:
        table(
            "IRC",
            [
                "species",
                "index",
                "role",
                "status",
                "match",
                "blockers",
                "path",
                "sha256",
                "atom_map",
                "rmsd_angstrom",
            ],
            paths,
        )
    if fragments:
        table(
            "Fragments",
            ["species", "index", "quantity", "hartree", "kj_mol", "kcal_mol", "eV"],
            fragments,
        )
    book.active = book["Reactions"]
