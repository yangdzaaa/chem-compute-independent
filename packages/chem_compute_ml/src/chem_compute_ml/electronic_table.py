"""Wide read-only view of saved electronic observations, including incomplete batches."""

import csv
import io
import json
import math
from collections.abc import Callable
from hashlib import sha256

from chem_compute_core.runtime_support import JsonDict

from chem_compute_ml.grouped_csv import MAX_TABLE_BYTES
from chem_compute_ml.matrix_regression import (
    DescriptorMatrix,
    _observation_source,
    check_dos_site,
    digest,
    electronic_features,
)


def _choose(available: list[str], selected: list[str] | None, axis: str) -> list[str]:
    items = available if selected is None else selected
    if (not items or len(set(items)) != len(items) or len(set(available)) != len(available)
            or not set(items) <= set(available)):
        raise ValueError("electronic_table_unknown_or_duplicate_" + axis)
    return items


def _cell(text: str | None) -> str:
    # Preserve exact identities instead of escaping unsafe formulas into different IDs.
    if text is None:
        return ""
    if not text.isprintable() or text.lstrip().startswith(("=", "+", "-", "@")):
        raise ValueError("unsafe_electronic_table_text")
    return text


def _rows(matrix: JsonDict, data: JsonDict, selected: set[str], names: list[str]) -> dict[str, JsonDict]:
    """Check the long-form stream against its stored wide view before projecting cells."""
    observations = data["observations_csv"]
    if sha256(observations.encode()).hexdigest() != data["observations_sha256"]:
        raise ValueError("electronic_observations_digest_mismatch")
    reader = csv.DictReader(io.StringIO(observations, newline=""), strict=True)
    header = reader.fieldnames
    if not header or len(set(header)) != len(header):
        raise ValueError("electronic_observations_header_mismatch")
    columns = data["feature_columns"]
    lookup = set(names)
    rows: dict[str, JsonDict] = {}
    for key, src, values, reasons in zip(
        data["samples"], matrix["provenance"], data["rows"], data["missing_reasons"], strict=True,
    ):
        meta = data["sample_metadata"][key]
        source = data["sources"][key]
        task = src.get("task_id")
        xml = src.get("source_sha256")
        if (src["id"] != key or task != meta.get("task_id") or task != source.get("task_id")
                or xml != source.get("source_sha256")):
            raise ValueError("electronic_table_identity_mismatch:" + key)
        cells: dict[str, JsonDict] = {}
        grids: dict[str, JsonDict] = {}
        for feature, reason in zip(columns, reasons, strict=True):
            row = next(reader, None)
            value = values[feature]
            if (
                not row or None in row or None in row.values()
                or row["sample_id"] != key or row["task_id"] != (task or "")
                or row["parent_id"] != (meta.get("parent_id") or "") or row["xml_sha256"] != (xml or "")
                or row["feature"] != feature or row["unit"] != data["feature_units"][feature]
                or row["source"] != data["feature_source"][feature]
                or (row["source_sha256"] and row["source_sha256"] != _observation_source(row["source"], source))
                or (value is not None and not row["source_sha256"])
                or json.loads(row["issues"]) != source["issues"]
                or row["missing_reason"] != (reason or "") or (value is None) != bool(reason)
                or (value is None and row["value"] != "")
                or (value is not None and (type(value) not in (int, float) or not math.isfinite(value)
                                           or float(row["value"]) != value))
            ):
                raise ValueError(f"electronic_observation_mismatch:{key}:{feature}")
            check_dos_site(row, source)
            if key in selected and feature in lookup:
                component = row["source"]
                if component in ("chgdiff", "spin_chgdiff") and component not in grids:
                    # The combined density alone cannot identify a subtraction.
                    hashes = json.loads(row["companion_hashes"])
                    if not isinstance(hashes, dict) or any(
                        source["hashes"].get(name) != check for name, check in hashes.items()
                    ):
                        raise ValueError("electronic_grid_sources_mismatch:" + key)
                    grid = source.get(component, {})
                    grids[component] = dict(
                        companion_hashes=hashes, grid=grid.get("grid"), spin_convention=grid.get("spin_convention"),
                    )
                cells[feature] = dict(
                    value=value, missing_reason=reason, source_sha256=row["source_sha256"] or None,
                    reference=row["reference"] or None, atoms=json.loads(row["atom_indices_1based"]),
                )
                if component in ("dos", "occupied"):
                    cells[feature].update(
                        sites=json.loads(row["resolved_sites"]), orbital=row["orbital"], spin=row["spin"],
                    )
        if key in selected:
            rows[key] = dict(
                sample_id=key, task_id=task, source_sha256=xml, parent_id=meta.get("parent_id"),
                parent_verified=meta.get("parent_verified"), issues=source["issues"],
                source_check=data.get("source_checks", {}).get(key, {}).get("status"),
                cells={name: cells[name] for name in names}, density_sources=grids,
            )
    if next(reader, None) is not None:
        raise ValueError("electronic_observations_extra_records")
    return rows


def project_table(
    result: JsonDict, file_sha: str, samples: list[str] | None, features: list[str] | None,
) -> JsonDict:
    if "result" in result:
        nested = result["result"]
        if not isinstance(nested, dict) or result.get("result_status") != nested.get("status"):
            raise ValueError("invalid_saved_electronic_envelope")
        result = nested
    data = result.get("dataset")
    matrix = result.get("feature_matrix")
    status = result.get("status")
    if (status not in ("ok", "partial", "blocked") or not isinstance(data, dict)
            or data.get("schema_version") != "vasp.electronic.dataset.v1" or not isinstance(matrix, dict)
            or data["samples"] != matrix["samples"] or data["dos_recipe_sha256"] != matrix["ml_export"]["recipe_sha256"]):
        raise ValueError("electronic_table_requires_detailed_result")
    if (data["window_ev"] != matrix["window_ev"] or data["near_fermi_ev"] != matrix["near_fermi_ev"]
            or data["dos_reference"] != matrix["reference"]):
        raise ValueError("dataset_matrix_mismatch")
    ids = _choose(data["samples"], samples, "sample")
    names = _choose(data["feature_columns"], features, "feature")
    if len(ids) * len(names) > 8192:
        raise ValueError("electronic_table_select_at_most_8192_cells")
    rows = _rows(matrix, data, set(ids), names)
    facets = {}
    for group in result["dataset_summary"].get("survey", {}).get("groups", []):
        for sample in group["samples"]:
            if sample in facets:
                raise ValueError("electronic_table_ambiguous_context:" + sample)
            facets[sample] = group.get("facet") or None
    for key, record in rows.items():
        check = data["source_checks"].get(key, {})
        structure = check.get("structure", {})
        source = data["sources"][key]
        record.update(
            declared_facet=facets.get(key), fermi_ev=source.get("fermi_ev"),
            resolved_sites=source.get("resolved_sites"), structure_check_reason=structure.get("reason"),
            site_labels_verified=structure.get("site_labels_verified"),
            task_identity_verified=check.get("task_identity_verified"),
        )
    # A complete-looking selection cannot lift a block on its parent.
    spin_density = "spin_chgdiff" in data["feature_source"].values()
    complete = status == "ok" and not spin_density
    csv_status = "unverified" if status == "ok" and spin_density else status
    recipes: dict[str, str] = {}
    if complete:
        validate: Callable[..., tuple[list[JsonDict], JsonDict, object]] = electronic_features
        _, spec, _ = validate(DescriptorMatrix.model_validate(matrix), data)
        # Use the normalized descriptor/method contract, never a sample
        # digest. A DOS column does not depend on optional companion files.
        dos = digest({k: v for k, v in spec.items() if k != "electronic"})
        full = digest(spec)
        for name in names:
            recipe = dos if data["feature_source"][name] == "dos" else full
            recipes[name] = digest([recipe, name])
    metadata: tuple[str, ...] = ("sample_id", "task_id", "source_sha256", "parent_id")
    if complete:
        # Carry the checked POSCAR byte key separately from the XML. A new
        # electronic calculation need not be an independent structure.
        metadata = (*metadata, "structure_sha256")
        for key, row in rows.items():
            row["structure_sha256"] = data["source_checks"][key]["structure"]["sha256"]
    missing = [f for f in names if any(row["cells"][f]["value"] is None for row in rows.values())]
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    header = [*metadata, "status", *names, *(f+"_unit" for f in names), *(f+"_missing_reason" for f in missing)]
    header.extend(name + "_recipe_sha256" for name in recipes)
    if len(set(map(str.casefold, header))) != len(header):
        raise ValueError("electronic_table_column_collision")
    writer.writerow([_cell(name) for name in header])
    units = [_cell(data["feature_units"][name]) for name in names]
    for key in ids:
        record = rows[key]
        cells = record["cells"]
        writer.writerow([
            *(_cell(record[k]) for k in metadata), csv_status,
            *(cells[f]["value"] for f in names), *units, *(_cell(cells[f]["missing_reason"]) for f in missing),
            *recipes.values(),
        ])
    content = output.getvalue()
    if len(content.encode()) > MAX_TABLE_BYTES:
        raise ValueError("electronic_table_too_large_select_fewer_cells")
    return dict(
        dos_reference=data["dos_reference"], window_ev=data["window_ev"], near_fermi_ev=data["near_fermi_ev"],
        source_status=status, compatibility=data["compatibility"]["status"], dos_recipe_sha256=data["dos_recipe_sha256"],
        file_sha256=file_sha, observations_sha256=data["observations_sha256"],
        source_blockers=result["dataset_summary"]["blockers"], original_calculation_files_reread=False,
        inspection_only_components=["spin_chgdiff"] if spin_density else [],
        complete_dataset_checked=complete, training_ready=False, observations_only=True,
        rows=[rows[key] for key in ids], features=[
            dict(name=f, unit=data["feature_units"][f], source=data["feature_source"][f],
                 **({"descriptor_recipe_sha256": recipes[f]} if complete else {})) for f in names
        ],
        missing_count=sum(cell["value"] is None for row in rows.values() for cell in row["cells"].values()),
        export=dict(format="csv", media_type="text/csv", content=content, sha256=sha256(content.encode()).hexdigest()),
    )
