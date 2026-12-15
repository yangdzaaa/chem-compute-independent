"""Consume the neutral electronic descriptor matrix without loading an engine."""

import hashlib
import json
from typing import Literal

from pydantic import Field

from chem_compute_ml.grouped_regression import Column, _Record


class MatrixLabel(_Record):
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


class MatrixRegression(_Record):
    export_model: bool = False
    operation: Literal["matrix_regression_v1"]
    feature_matrix: DescriptorMatrix
    labels: list[MatrixLabel]
    target: Column
    seed: int
    trees: int = 64
    folds: int
    coverage: float | None = None


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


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
        methods.add(digest({k: v for k, v in method.items() if not (combined and k == "ISPIN")}))
        if len(values) != len(names) or len(reasons) != len(names):
            raise ValueError(f"matrix_width_mismatch:{key}")
        for name, value, reason in zip(names, values, reasons, strict=True):
            if value is None or reason is not None:
                raise ValueError(f"missing_descriptor:{key}:{name}:{reason}")
        if tuple(values) in vectors:
            raise ValueError(f"duplicate_feature_vector:{key}")
        vectors.add(tuple(values))
    if len(methods) != 1:
        raise ValueError("mixed_descriptor_methods")
    spec = matrix.model_dump(
        exclude={
            "samples",
            "provenance",
            "values",
            "missing_reasons",
            "method_compatibility_verified",
        }
    )
    spec["method_sha256"] = methods.pop()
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
        if label.source_sha256.lower() != src["source_sha256"].lower():
            raise ValueError(f"label_source_mismatch:{key}")
        rows.append(dict(**label.model_dump(exclude={"source_sha256"}), values=values))
    return dict(
        request.model_dump(exclude={"feature_matrix", "labels", "operation"}),
        operation="grouped_regression_v1",
        features=features,
        rows=rows,
    ), dict(
        spec=spec,
        provenance=matrix.provenance,
        matrix_sha256=digest(raw["feature_matrix"]),
        method_compatibility_verified=False,
        source_files_reread=False,
    )
