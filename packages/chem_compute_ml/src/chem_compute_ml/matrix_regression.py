"""Consume the neutral electronic descriptor matrix without loading an engine."""

import csv
import hashlib
import io
import json
from typing import Literal
from urllib.parse import quote

from pydantic import Field, model_validator

from chem_compute_ml.grouped_regression import Column, _Record


class MatrixLabel(_Record):
    reference: str | None = None
    settings_hash: str | None = None
    task_id: str | None = None
    material_class: str | None = None
    sample_id: str
    source_sha256: str = Field(pattern="^[a-fA-F0-9]{64}$")
    label: float
    material_id: str
    parent_id: str
    rotation_group: str
    split: Literal["train", "calibration", "test"] | None = None
    species: str | None = None
    element: str | None = None


class DescriptorMatrix(_Record):
    compatibility: dict | None = None
    training_ready: bool | None = None
    ml_export: dict | None = None
    samples: list[str] = Field(min_length=1)
    columns: list[dict[str, str]] = Field(min_length=1)
    values: list[list[float | None]]
    provenance: list[dict]
    missing_reasons: list[list[str | None]]
    reference: Literal["E-E_F per sample"]
    normalization: Literal["cell or sum of selected atoms"]
    width: Literal["weighted standard deviation"]
    window_ev: list[float]
    near_fermi_ev: list[float]
    imputed: Literal[False]
    method_compatibility_verified: bool
    selections: list[dict]

    @model_validator(mode="before")
    @classmethod
    def check_export(cls, raw):
        # Compare hashes before coercing integer windows or trimming CSV line endings.
        if isinstance(raw, dict) and {"compatibility", "training_ready", "ml_export"} & raw.keys():
            try:
                _validate_export(raw)
            except (AttributeError, KeyError, TypeError, csv.Error) as exc:
                raise ValueError("malformed_dos_export") from exc
        elif isinstance(raw, dict) and (
            raw.get("method_compatibility_verified") is True
            or any(
                isinstance(src, dict)
                and isinstance(src.get("method"), dict)
                and "potential_family" in src["method"]
                for src in raw.get("provenance") or []
            )
        ):
            raise ValueError("missing_dos_export_evidence")
        return raw


class MatrixRegression(_Record):
    export_model: bool = False
    operation: Literal["matrix_regression_v1"]
    feature_matrix: DescriptorMatrix
    labels: list[MatrixLabel]
    target: Column
    seed: int
    trees: int = 64
    folds: int | None = None
    leave_out_by: Literal["element", "material_class"] | None = None
    coverage: float | None = None


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _validate_export(raw):
    compatibility = raw.get("compatibility")
    export = raw.get("ml_export")
    if (
        not isinstance(export, dict)
        or export.get("status") != "features_only"
        or export.get("blockers") != []
        or export.get("training_ready") is not False
        or raw.get("training_ready") is not False
    ):
        raise ValueError("blocked_or_incomplete_dos_export")
    if (
        not isinstance(compatibility, dict)
        or compatibility.get("policy") != "vasp.xml.dos.strict.v1"
        or compatibility.get("status") != "compatible"
        or compatibility.get("issues") != {}
        or compatibility.get("mismatches") != {}
        or compatibility.get("reference") != raw.get("reference")
        or raw.get("method_compatibility_verified") is not True
    ):
        raise ValueError("dos_compatibility_unconfirmed")
    recipe = {
        k: raw[k]
        for k in (
            "reference",
            "normalization",
            "window_ev",
            "near_fermi_ev",
            "width",
            "selections",
            "columns",
        )
    }
    if export.get("recipe_sha256") != digest(recipe):
        raise ValueError("dos_recipe_digest_mismatch")
    names = [
        "dos."
        + ".".join(
            quote(col[k], safe="").replace(".", "%2E")
            for k in ("site", "orbital", "spin", "metric")
        )
        for col in raw["columns"]
    ]
    metadata = ["sample_id", "task_id", "source_sha256"]
    if (
        export.get("feature_columns") != names
        or export.get("excluded_columns") != metadata
        or export.get("feature_units")
        != {n: c["unit"] for n, c in zip(names, raw["columns"], strict=True)}
    ):
        raise ValueError("dos_export_columns_mismatch")
    content = export.get("csv")
    if not isinstance(content, str) or hashlib.sha256(content.encode()).hexdigest() != export.get(
        "sha256"
    ):
        raise ValueError("dos_csv_digest_mismatch")
    reader = csv.reader(io.StringIO(content, newline=""))
    if next(reader, None) != metadata + names:
        raise ValueError("dos_csv_header_mismatch")
    tasks = set()
    for key, src, values, line in zip(
        raw["samples"], raw["provenance"], raw["values"], reader, strict=True
    ):
        task = src.get("task_id")
        if (
            not isinstance(task, str)
            or task.strip() != task
            or task.lower() in {"", "unknown", "none", "n/a", "?"}
            or task in tasks
            or key != key.strip()
            or line[:3] != [key, task, src.get("source_sha256")]
        ):
            raise ValueError("dos_task_or_source_conflict")
        tasks.add(task)
        if [float(v) for v in line[3:]] != values:
            raise ValueError("dos_csv_values_mismatch")
        if any(src.get(k) is not True for k in ("ionic_converged", "electronic_converged")):
            raise ValueError("dos_convergence_unconfirmed")
        _validate_method(src)
    if len(tasks) < 2:
        raise ValueError("dos_compatibility_requires_multiple_samples")


def _validate_method(src):
    method = src.get("method")
    if not isinstance(method, dict) or method.get("vasp_version") != src.get("version"):
        raise ValueError("dos_method_or_version_mismatch")
    if not str(src.get("version")).startswith(("5.", "6.")) or method.get("ISPIN") not in (1, 2):
        raise ValueError("dos_invalid_version_or_spin")
    required = set(
        [
            "ISPIN",
            "LSORBIT",
            "LNONCOLLINEAR",
            "LORBIT",
            "GGA",
            "LMETAGGA",
            "LHFCALC",
            "LDAU",
            "LUSE_VDW",
            "PREC",
            "LASPH",
            "NEDOS",
            "ICHARG",
            "EDIFF",
            "ISMEAR",
            "SIGMA",
            "ENCUT",
            "IVDW",
            "kpoints",
            "vasp_version",
            "potential_family",
        ]
    )
    for flag, fields in (
        ("LMETAGGA", "METAGGA"),
        ("LDAU", "LDAUTYPE LDAUU LDAUJ LDAUL species_order"),
        ("LHFCALC", "AEXX HFSCREEN"),
    ):
        if method.get(flag):
            required.update(fields.split())
    if method.get("LORBIT") in (0, 1, 2, 5):
        required.update(("RWIGS", "species_order"))
    if method.get("LORBIT") == 14:
        required.update(("EMIN", "EMAX"))
    for field in required:
        value = method.get(field)
        if (
            value is None
            or value == []
            or str(value).strip().lower() in ("", "?", "unknown", "n/a")
        ):
            raise ValueError("dos_missing_method:" + field)
    mesh = method["kpoints"]
    if (
        not isinstance(mesh, list)
        or len(mesh) != 3
        or mesh[0] not in ("Gamma", "Monkhorst")
        or any(not isinstance(v, list) or len(v) != 3 for v in mesh[1:])
        or any(type(n) is not int or n < 1 for n in mesh[1])
    ):
        raise ValueError("dos_invalid_kpoints")


def unpack(matrix):
    import re

    names = []
    if any(len(w) != 2 or w[0] >= w[1] for w in (matrix.window_ev, matrix.near_fermi_ev)):
        raise ValueError("invalid_dos_window")
    selected = {(s["site"], s["orbital"]) for s in matrix.selections}
    for col in matrix.columns:
        metric = col["metric"]
        if (
            metric not in {"states", "center_ev", "width_ev", "near_fermi_states"}
            or col["unit"] != ("eV" if metric.endswith("_ev") else "states")
            or col["spin"] not in {"combined", "up", "down", "sum", "unpolarized"}
            or (col["site"], col["orbital"]) not in selected
        ):
            raise ValueError("invalid_descriptor_or_unit")
        names.append("/".join(col[k] for k in ("site", "orbital", "spin", "metric")))
    if len(set(names)) != len(names) or len(set(matrix.samples)) != len(matrix.samples):
        raise ValueError("duplicate_sample_or_descriptor")
    sources = set()
    vectors = set()
    methods = set()
    combined = all(c["spin"] == "combined" for c in matrix.columns)
    for key, src, values, reasons in zip(
        matrix.samples, matrix.provenance, matrix.values, matrix.missing_reasons, strict=True
    ):
        sha = src.get("source_sha256")
        if (
            src.get("id") != key
            or src.get("source_verified") is not True
            or src.get("source_error")
            or src.get("electronic_converged") is False
            or src.get("ionic_converged") is False
            or not isinstance(sha, str)
            or not re.fullmatch("[a-fA-F0-9]{64}", sha)
            or sha.lower() in sources
        ):
            raise ValueError(f"unverified_misaligned_or_duplicate_source:{key}")
        sources.add(sha.lower())
        method = src.get("method")
        if (
            not isinstance(method, dict)
            or not method
            or type(src.get("fermi_ev")) not in (float, int)
        ):
            raise ValueError(f"missing_method_or_fermi:{key}")
        if src.get("reference", matrix.reference) != matrix.reference:
            raise ValueError("mixed_energy_reference")
        channel = src.get("matrix_channel")
        if combined and channel != {1: "unpolarized", 2: "sum"}.get(method.get("ISPIN")):
            raise ValueError("matrix_channel_mismatch")
        if not combined and channel != "resolved":
            raise ValueError("matrix_channel_mismatch")
        methods.add(
            digest(
                {
                    k: v
                    for k, v in method.items()
                    if not (combined and matrix.ml_export is None and k == "ISPIN")
                }
            )
        )
        if len(values) != len(names) or len(reasons) != len(names):
            raise ValueError(f"matrix_width_mismatch:{key}")
        for name, value, reason in zip(names, values, reasons, strict=True):
            if value is None or reason is not None:
                raise ValueError(f"missing_descriptor:{key}:{name}:{reason}")
        identity = tuple(values)
        if matrix.ml_export:
            sites = src.get("resolved_sites")
            if (
                not isinstance(sites, list)
                or {(s["site"], s["orbital"]) for s in sites} != selected
            ):
                raise ValueError("dos_missing_resolved_sites")
            identity = (identity, digest([s["species"] for s in sites]))
        if identity in vectors:
            raise ValueError(f"duplicate_feature_vector:{key}")
        vectors.add(identity)
    if len(methods) != 1:
        raise ValueError("mixed_descriptor_methods")
    spec = matrix.model_dump(
        exclude={
            "compatibility",
            "training_ready",
            "ml_export",
            "samples",
            "provenance",
            "values",
            "missing_reasons",
            "method_compatibility_verified",
        }
    )
    spec["method_sha256"] = methods.pop()
    if matrix.ml_export:
        spec["compatibility_policy"] = matrix.compatibility["policy"]
    features = [
        dict(name=name, unit=col["unit"], source="DOS:" + digest(spec))
        for name, col in zip(names, matrix.columns, strict=True)
    ]
    return features, spec


def convert(raw):
    request = MatrixRegression.model_validate(raw)
    matrix = request.feature_matrix
    features, spec = unpack(matrix)
    labels = {r.sample_id: r for r in request.labels}
    if len(labels) != len(request.labels) or set(labels) != set(matrix.samples):
        raise ValueError("matrix_label_id_mismatch")
    rows = []
    for key, src, values in zip(matrix.samples, matrix.provenance, matrix.values, strict=True):
        label = labels[key]
        if label.task_id is not None and label.task_id != src.get("task_id"):
            raise ValueError(f"label_task_mismatch:{key}")
        if label.source_sha256.lower() != src["source_sha256"].lower():
            raise ValueError(f"label_source_mismatch:{key}")
        rows.append(dict(**label.model_dump(), values=values))
    return dict(
        request.model_dump(exclude={"feature_matrix", "labels", "operation"}),
        operation="grouped_regression_v1",
        features=features,
        rows=rows,
    ), dict(
        spec=spec,
        provenance=matrix.provenance,
        matrix_sha256=digest(raw["feature_matrix"]),
        method_compatibility_verified=matrix.ml_export is not None,
        task_identity_verified=False,
        potential_bytes_verified=False,
        duplicate_feature_values=len({tuple(row) for row in matrix.values}) < len(rows),
        source_files_reread=False,
    )
