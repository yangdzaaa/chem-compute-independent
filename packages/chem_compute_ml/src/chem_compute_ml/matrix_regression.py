"""Consume the neutral electronic descriptor matrix without loading an engine."""

import csv
import hashlib
import io
import json
from itertools import pairwise
from typing import Literal
from urllib.parse import quote, unquote

from chem_compute_core.runtime_support import JsonDict
from pydantic import Field, model_validator

from chem_compute_ml.candidate_eligibility import ExactIdentifier, GroupKey
from chem_compute_ml.grouped_regression import (
    Column,
    GroupedRegression,
    LabelEvidence,
    ModelFamily,
    SissoppOptions,
    SymbolicOptions,
    TuningOptions,
    _Record,
    fit_request,
)
from chem_compute_ml.regression_acquisition import (
    AcquisitionFeedback,
    bind_feedback,
    feedback_choices,
)


class MatrixLabel(_Record):
    reference: str | None = None
    settings_hash: str | None = None
    task_id: ExactIdentifier | None = Field(
        default=None, description="May be omitted for a matched electronic dataset with a recorded task.",
    )
    material_class: str | None = None
    sample_id: ExactIdentifier
    source_sha256: str = Field(pattern="^[a-fA-F0-9]{64}$")
    label: float
    material_id: GroupKey
    parent_id: GroupKey | None = Field(
        default=None, description="Required unless the same electronic dataset records the parent.",
    )
    rotation_group: GroupKey
    split: Literal["train", "calibration", "test"] | None = None
    species: str | None = None
    element: str | None = None
    reference_available_at: str | None = None
    label_evidence: LabelEvidence | None = Field(default=None, exclude_if=lambda value: value is None)


class DescriptorMatrix(_Record):
    compatibility: dict | None = None
    training_ready: bool | None = None
    ml_export: dict | None = None
    samples: list[ExactIdentifier] = Field(min_length=1)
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


class MatrixDescriptorBatch(_Record):
    feature_matrix: JsonDict
    labels: list[JsonDict] | Literal["completed_from_study"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    dataset: JsonDict | None = Field(default=None, exclude_if=lambda value: value is None)
    adsorption_study: JsonDict | None = Field(default=None, exclude_if=lambda value: value is None)


class ReusedMatrixBatch(_Record):
    """Add fresh labels using an earlier feedback matrix and dataset in this same request and target."""
    reuse_descriptors_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    labels: list[JsonDict] = Field(min_length=1)


class MatrixRegression(_Record):
    feedback: AcquisitionFeedback | None = None
    select_k: int | None = Field(default=None, ge=1)
    permutation_repeats: int = Field(default=0, ge=0, le=100)
    additional_batches: list[MatrixDescriptorBatch | ReusedMatrixBatch] = Field(default_factory=list)
    dataset: dict | None = None
    export_model: bool = False
    verify_reload: bool = Field(default=False, exclude_if=lambda value: not value)
    operation: Literal["matrix_regression_v1"]
    feature_matrix: DescriptorMatrix
    labels: list[MatrixLabel]
    target: Column
    seed: int
    trees: int = 64
    folds: int | None = None
    leave_out_by: Literal["element", "material_class", "parent_id", "material_id"] | None = None
    coverage: float | None = None
    prospective_holdout: bool = False
    model_family: ModelFamily = Field(
        default="random_forest", exclude_if=lambda value: value == "random_forest"
    )
    symbolic: SymbolicOptions | None = Field(default=None, exclude_if=lambda value: value is None)
    sissopp: SissoppOptions | None = Field(default=None, exclude_if=lambda value: value is None)
    export_bayesian_reference: bool = Field(default=False, exclude_if=lambda value: not value)
    tuning: TuningOptions | None = Field(default=None, exclude_if=lambda value: value is None)


class StudyRegression(MatrixRegression):
    adsorption_study: dict
    labels: list[MatrixLabel] | None = None
    target: Column | None = None


def digest(data: object) -> str:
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


def unpack(matrix: DescriptorMatrix) -> tuple[list[JsonDict], JsonDict]:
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
    spin_channels: dict[object, str] = {1: "unpolarized", 2: "sum"}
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
        if combined and channel != spin_channels.get(method.get("ISPIN")):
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
        identity: tuple[object, ...] = tuple(values)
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
        if not matrix.compatibility:
            raise ValueError("missing_dos_export_evidence")
        spec["compatibility_policy"] = matrix.compatibility["policy"]
    features = [
        dict(name=name, unit=col["unit"], source="DOS:" + digest(spec))
        for name, col in zip(names, matrix.columns, strict=True)
    ]
    return features, spec


def candidate_metadata_matches(declared, observed):
    """Compare available identity fields and normalize tagged adsorbate symbols."""
    from collections import Counter

    for field in ("parent_id", "material_id", "rotation_group", "element", "species"):
        claim, evidence = declared.get(field), observed.get(field)
        if claim is None or evidence is None:
            continue
        if field == "species" and isinstance(evidence, list):
            if not evidence:
                continue
            from ase.formula import Formula

            try:
                if Formula(claim, strict=True).count() == Counter(evidence):
                    continue
            except (ValueError, TypeError):
                pass
            return False
        if claim != evidence:
            return False
    return True


def electronic_identity(data: JsonDict, src: JsonDict, values: list[float]) -> dict[str, str]:
    """Bind exact observed conditions, not equivalent chemistry or a verified task."""
    key = src["id"]
    structure = data["source_checks"][key]["structure"]["sha256"]
    observation = digest([
        structure, src["method"], src["fermi_ev"], src["resolved_sites"],
        data["sample_metadata"][key].get("site_label"),
        data["sample_metadata"][key].get("species"), list(map(float, values)),
    ])
    return dict(structure_sha256=structure, electronic_observation_sha256=observation)


# Older v1 observations have no component_files. Their primary filenames
# are fixed; new exports carry the resolved filenames (including compression).
_PRIMARY = {
    "locpot": "LOCPOT", "bader": "ACF.dat", "moments": "OUTCAR",
    "ddec": "DDEC6_even_tempered_net_atomic_charges.xyz",
    "elf": "ELFCAR", "chgdiff": "CHGDIFF", "coop": "COOPCAR.lobster", "cohp": "COHPCAR.lobster",
}


def _observation_source(component: str, audit: JsonDict) -> str:
    if component in ("dos", "bands", "occupied"):
        return str(audit["source_sha256"])
    # New observation-only components may have a resolved source without a
    # legacy default. The training allow-list in electronic_features stays strict.
    declared = audit.get("component_files", {})
    files = declared[component] if component in declared else [_PRIMARY[component]]
    if not isinstance(files, list) or not files or not isinstance(files[0], str):
        raise ValueError("missing_observation_component_file:" + component)
    value = audit["hashes"].get(files[0])
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("missing_observation_component_hash:" + component)
    return value


def check_dos_site(row: JsonDict, source: JsonDict) -> None:
    """Cross-check site projections in detailed observations, not just their numbers."""
    if row["source"] not in ("dos", "occupied") or not row["value"]:
        return
    _, site_key, orbital_key, spin, _ = row["feature"].split(".")
    site, orbital = unquote(site_key), unquote(orbital_key)
    sites = [s for s in source["resolved_sites"] if s["site"] == site and s["orbital"] == orbital]
    atoms = sorted({i for s in sites for i in s["atoms"]})
    if (row["spin"] != spin or row["orbital"] != orbital or row["reference"] != "E-E_F"
            or float(row["fermi_ev"]) != source["fermi_ev"]
            or json.loads(row["resolved_sites"]) != ([site] if sites else [])
            or json.loads(row["atom_indices_1based"]) != atoms):
        raise ValueError(f"dos_site_observation_mismatch:{row['sample_id']}:{row['feature']}")


def electronic_features(matrix, data):
    features, spec = unpack(matrix)
    if data is None:
        return features, spec, matrix.values
    if (
        not matrix.ml_export
        or data["schema_version"] != "vasp.electronic.dataset.v1"
        or data["samples"] != matrix.samples
        or data["compatibility"] != matrix.compatibility
        or data["dos_reference"] != matrix.reference
        or data["dos_recipe_sha256"] != matrix.ml_export["recipe_sha256"]
        or data["window_ev"] != matrix.window_ev
        or data["near_fermi_ev"] != matrix.near_fermi_ev
    ):
        raise ValueError("dataset_matrix_mismatch")
    if set(data["sample_metadata"]) != set(matrix.samples):
        raise ValueError("dataset_sample_metadata_mismatch")
    cols = data["feature_columns"]
    units = data["feature_units"]
    dos = matrix.ml_export["feature_columns"]
    if any(
        data["feature_source"].get(c) != "dos"
        or units.get(c) != matrix.ml_export["feature_units"][c]
        for c in dos
    ):
        raise ValueError("dataset_dos_source_or_unit_mismatch")
    if any(
        data["feature_source"].get(c)
        not in {"bands", "occupied", *_PRIMARY}
        or c.casefold()
        in {
            "label",
            "target",
            "delta_e_ev",
            "energy_ev",
            "terms_ev",
            "total_ev",
            "task_id",
            "sample_id",
            "parent_id",
            "material_id",
            "rotation_group",
        }
        for c in cols[len(dos) :]
    ):
        raise ValueError("undeclared_or_leaking_descriptor")
    if len(set(cols)) != len(cols) or set(cols) != set(units) or cols[: len(dos)] != dos:
        raise ValueError("dataset_columns_mismatch")
    for k, reasons in zip(matrix.samples, data["missing_reasons"], strict=True):
        for col, reason in zip(cols, reasons, strict=True):
            if reason is not None:
                raise ValueError(f"missing_feature:{k}:{col}:{reason}")
    for field, sha in (("csv", "sha256"), ("observations_csv", "observations_sha256")):
        if not data[field] or hashlib.sha256(data[field].encode()).hexdigest() != data[sha]:
            raise ValueError("missing_or_invalid_dataset_" + field)
    reader = csv.reader(io.StringIO(data["csv"], newline=""))
    if next(reader, None) != ["sample_id", "task_id", "source_sha256", *cols]:
        raise ValueError("dataset_header_mismatch")
    observations = csv.DictReader(io.StringIO(data["observations_csv"], newline=""))
    header = observations.fieldnames
    if not header or len(header) != len(set(header)):
        raise ValueError("dataset_observation_header_mismatch")
    values = []
    for src, record, line, base in zip(
        matrix.provenance, data["rows"], reader, matrix.values, strict=True
    ):
        key = src["id"]
        audit = data["sources"][key]
        check = data["source_checks"][key]
        structure = check["structure"].get("sha256")
        if (
            check.get("status") != "matched" or check.get("source_sha256_verified") is not True
            or not isinstance(structure, str) or len(structure) != 64
            or any(c not in "0123456789abcdef" for c in structure)
        ):
            raise ValueError("dataset_unverified_structure_or_source:" + key)
        if (
            line[:3] != [key, src["task_id"], src["source_sha256"]]
            or audit["issues"]
            or any(
                src[k] != audit[k]
                for k in ("source_sha256", "task_id", "fermi_ev", "resolved_sites")
            )
            or data["sample_metadata"][key]["task_id"] != src["task_id"]
            or data["source_checks"][key]["structure"]["status"] != "matched"
        ):
            raise ValueError("dataset_unverified_source:" + key)
        vector = [record[c] for c in cols]
        if vector[: len(dos)] != base or vector != list(map(float, line[3:])):
            raise ValueError("dataset_values_mismatch:" + key)
        meta = data["sample_metadata"][key]
        species = meta.get("species", [])
        if (
            not isinstance(species, list)
            or not all(isinstance(symbol, str) for symbol in species)
            or meta.get("ordered_elements", []) != species
        ):
            raise ValueError(f"candidate_adsorption_metadata_mismatch: {key}:species")
        origins = {name: meta.get(name) or "" for name in ("parent_id", "substrate_id", "site_label")}
        origins["species"] = ",".join(species)
        hashes = {component: _observation_source(component, audit)
                  for component in {data["feature_source"][col] for col in cols}}
        for col, v in zip(cols, vector, strict=True):
            obs = next(observations, None)
            if (
                not obs
                or obs["sample_id"] != key
                or obs["task_id"] != src["task_id"]
                or obs["feature"] != col
                or obs["source"] != data["feature_source"][col]
                or obs["unit"] != units[col]
                or obs["missing_reason"]
                or float(obs["value"]) != v
                or obs["source_sha256"] != hashes[obs["source"]]
                or obs.get("xml_sha256", src["source_sha256"]) != src["source_sha256"]
                or ("fermi_ev" in obs and float(obs["fermi_ev"]) != src["fermi_ev"])
            ):
                raise ValueError(f"dataset_observation_mismatch:{key}:{col}")
            if "atom_indices_1based" in obs:  # Older exports lack per-cell site metadata.
                check_dos_site(obs, audit)
            for field, expected in origins.items():
                if obs.get(field) != expected:
                    raise ValueError(f"candidate_adsorption_metadata_mismatch: {key}:{field}")
        values.append(vector)
    if next(observations, None):
        raise ValueError("unexpected_dataset_observations")
    spec["electronic"] = {
        k: data[k]
        for k in (
            "feature_columns",
            "feature_units",
            "feature_source",
            "max_range_ev",
            "conventions",
            "dos_recipe_sha256",
        )
    }
    return (
        [dict(name=c, unit=units[c], source="electronic:" + digest(spec)) for c in cols],
        spec,
        values,
    )


def _check_study_features(
    request: JsonDict, study: JsonDict, lines: list[dict[str, str]], header: list[str] | None,
) -> None:
    """Bind the study's reported descriptor subset to the actual training table by sample ID."""
    associations = study["associations"]
    units = {a["feature"]: a["unit"] for a in associations}
    if (
        len(units) != len(associations) or study.get("feature_units", units) != units
        or not header or len(header) != len(set(header)) or not units.keys() <= set(header)
    ):
        raise ValueError("adsorption_feature_header_mismatch")
    data = request.get("dataset")
    matrix = request["feature_matrix"]
    if data is not None:
        source_units = data["feature_units"]
        rows = dict(zip(data["samples"], data["rows"], strict=True))
    else:
        # Earlier DOS-only handoffs have no separate dataset or study.feature_units.
        export = matrix["ml_export"]
        source_units = export["feature_units"]
        rows = {
            key: dict(zip(export["feature_columns"], values, strict=True))
            for key, values in zip(matrix["samples"], matrix["values"], strict=True)
        }
    for name, unit in units.items():
        if source_units.get(name) != unit:
            raise ValueError("adsorption_feature_unit_mismatch:" + name)
    for line in lines:
        key = line["sample_id"]
        if key not in rows or None in line:
            raise ValueError("adsorption_feature_row_mismatch:" + key)
        for name in units:
            if float(line[name]) != rows[key][name]:
                raise ValueError(f"adsorption_feature_mismatch:{key}:{name}")


def _study_request(raw, *, partial_labels=False):
    from math import fsum, isclose

    request = dict(raw)
    study = request.pop("adsorption_study")
    handoff = study["ml_handoff"]
    if handoff.get("leave_out_by") == "element" and not request.get("leave_out_by"):
        request["leave_out_by"] = "element"
    content = study["observations_csv"]
    if (
        study["summary"]["blockers"]
        or study["summary"].get("ml_blockers")
        or study.get("convention")
        != "Vasprun.final_energy: adsorbed - clean - one isolated adsorbate (eV/cell)"
        or handoff["blockers"]
        or not study["associations"]
        or hashlib.sha256(content.encode()).hexdigest() != study["sha256"]
    ):
        raise ValueError("blocked_or_invalid_adsorption_study")
    target = request.setdefault("target", handoff["target"])
    if target != handoff["target"] or target != dict(
        name="delta_e_ev", unit="eV/cell", source="vasp.final_energy.v1"
    ):
        raise ValueError("adsorption_target_mismatch")
    stratum = study["associations"][0]["stratum"]
    if any(a["stratum"] != stratum for a in study["associations"]):
        raise ValueError("mixed_adsorption_strata")
    ref = stratum["isolated_sha256"]
    method = request["feature_matrix"]["provenance"][0]["method"]
    settings = digest(
        [
            method,
            [
                ref,
                stratum["site"],
                stratum["coverage_ml"],
                json.dumps(stratum["corrections"], sort_keys=True),
            ],
        ]
    )
    supplied_labels = request.setdefault("labels", handoff["labels"])
    labels = {r["sample_id"]: r for r in supplied_labels}
    reader = csv.DictReader(io.StringIO(content))
    lines = list(reader)
    expected = {r["sample_id"] for r in handoff["labels"]}
    for field, records in (
        ("handoff", handoff["labels"]),
        ("observations", study["observations"]),
        ("labels", supplied_labels),
    ):
        from collections import Counter

        counts = Counter(r["sample_id"] for r in records)
        selected_subset = (
            partial_labels and field == "labels" and counts and counts.keys() <= expected
        )
        if (counts.keys() != expected and not selected_subset) or len(counts) != len(records):
            raise ValueError(
                f"adsorption_sample_mismatch {field} missing={sorted(expected - counts.keys())[:5]} "
                f"extra={sorted(counts.keys() - expected)[:5]} "
                f"duplicate={[k for k, n in counts.items() if n > 1][:5]}"
            )
    if len(lines) != len(expected):
        raise ValueError(
            f"adsorption_csv_count_mismatch expected={len(expected)} actual={len(lines)}"
        )
    _check_study_features(request, study, lines, reader.fieldnames)
    cleaned = {}
    references = {}
    for line, obs, label in zip(lines, study["observations"], handoff["labels"], strict=True):
        key = obs["sample_id"]
        supplied = labels.get(key, label)
        ads, clean, gas = obs["terms_ev"]
        sha = obs["clean"]["source_sha256"]
        metadata = request["dataset"]["sample_metadata"][key] if request.get("dataset") else {}
        if (
            obs["isolated"]["source_sha256"].lower() != ref
            or line["isolated_sha256"].lower() != ref
            or label["reference"] != "isolated:" + ref
        ):
            raise ValueError(f"adsorption_evidence_mismatch:{key}:isolated_reference:{obs['substrate_id']}")
        if (
            obs["reason"]
            or (
                "element" in line
                and (
                    obs.get("element") != line["element"] or label.get("element") != line["element"]
                )
            )
            or any(
                k in line and float(line[k]) != v
                for k, v in zip(
                    ("adsorbed_ev", "clean_ev", "isolated_ev"), (ads, clean, gas), strict=True
                )
            )
            or any(
                metadata[k] != obs.get(k)
                for k in ("parent_id", "species", "site_label", "substrate_id", "task_id")
                if k in metadata
            )
            or references.setdefault(sha, clean) != clean
            or references.setdefault(ref, gas) != gas
            or len({sha.lower(), ref, obs["source_sha256"].lower()}) != 3
            or line["configuration_id"] != obs["configuration_id"]
            or line["substrate_id"] != obs["substrate_id"]
            or line["reason"]
            or obs["coverage_ml"] != stratum["coverage_ml"]
            or float(line["coverage_ml"]) != obs["coverage_ml"]
            or obs["site_label"] != stratum["site"]
            or line["site_label"] != obs["site_label"]
            or label["settings_hash"] != settings
            or line["clean_sha256"] != sha
            or cleaned.setdefault(sha.lower(), obs["parent_id"]) != obs["parent_id"]
            or any(
                obs[k] != label[k] or line[k] != obs[k]
                for k in (
                    "sample_id",
                    "task_id",
                    "source_sha256",
                    "material_id",
                    "parent_id",
                    "rotation_group",
                )
            )
            or any(supplied[k] != v for k, v in label.items())
            or not isclose(fsum([ads, -clean, -gas]), label["label"], abs_tol=1e-9, rel_tol=0)
            or float(line["delta_e_ev"]) != obs["delta_e_ev"]
            or obs["delta_e_ev"] != label["label"]
        ):
            raise ValueError("adsorption_evidence_mismatch:" + key)
    return request


def _completed_study_labels(extra: JsonDict, feedback: AcquisitionFeedback) -> list[JsonDict]:
    """Slice the handoff, not the study: all observations must still pass _study_request."""
    done = {r.sample_id for r in feedback.outcomes if r.status == "completed"}
    choices, _ = feedback_choices(feedback)
    labels: list[JsonDict] = []
    for source in extra["adsorption_study"]["ml_handoff"]["labels"]:
        key = source["sample_id"]
        if key not in done:
            continue
        label = dict(source)
        # The study exports atom tags in the dataset, not an adsorbate formula
        # in each label. Preserve the selected spelling only with matching tags.
        species = choices.get(key, {}).get("species")
        if species and "species" not in label:
            dataset = extra.get("dataset")
            metadata = dataset["sample_metadata"][key] if dataset else {}
            if (
                not isinstance(metadata, dict) or not metadata.get("species")
                or metadata["species"] != metadata.get("ordered_elements")
            ):
                raise ValueError("missing_adsorption_species_evidence:" + key)
            label["species"] = species  # candidate_metadata_matches checks stoichiometry.
        labels.append(label)
    return labels


def _register_clean_sources(
    owners: dict[str, tuple[str, str, str]], study: JsonDict, selected: list[str],
) -> None:
    """Preserve the study's clean-source identity across independent exports."""
    included = set(selected)
    for obs in study["observations"]:
        key = obs["sample_id"]
        if key not in included:
            continue
        sha = obs["clean"]["source_sha256"].lower()
        identity = (obs["material_id"], obs["parent_id"], key)
        previous = owners.setdefault(sha, identity)
        if previous[:2] != identity[:2]:
            raise ValueError(f"clean_source_conflict: {previous[2]} and {key} require the same material_id and parent_id")


def convert(raw, *, partial_from=None, partial_labels=False, joint_projection=False):
    if raw.get("feedback") is not None or raw.get("additional_batches"):
        # Recover the batch boundaries once. Re-converting every prefix used
        # to re-read the same DOS exports and study tables in every round.
        batches = raw.get("additional_batches") or []
        rounds: list[tuple[int, AcquisitionFeedback]] = []
        if raw.get("feedback") is not None:
            feedback: AcquisitionFeedback | None = AcquisitionFeedback.model_validate(raw["feedback"])
            partial_from = len(batches)
            while feedback is not None:
                partial_from -= feedback.new_batches
                if partial_from < 0:
                    raise ValueError("acquisition_feedback_requires_new_matrix_batches")
                rounds.append((partial_from, feedback))
                feedback = feedback.previous
        base = {k: v for k, v in raw.items() if k not in ("additional_batches", "feedback")}
        batch, info = convert(base)
        offsets = [len(batch["rows"])]
        datasets = [base.get("dataset")]
        sources: dict[str, JsonDict] = {}
        descriptor_inputs: dict[str, JsonDict] = {}
        clean_owners: dict[str, tuple[str, str, str]] = {}
        if batches:
            info["batch_hashes"] = [info["matrix_sha256"]]
            if "study_scope" in info:
                info["study_batches"] = [info.pop("study_scope")]
                _register_clean_sources(clean_owners, base["adsorption_study"], info["trainable_samples"])
        batch_round = {
            i: item for start, item in rounds for i in range(start, start + item.new_batches)
        }
        for index, extra in enumerate(batches):
            if isinstance(extra, dict) and "reuse_descriptors_sha256" in extra:
                reuse = ReusedMatrixBatch.model_validate(extra)
                source = sources.get(reuse.reuse_descriptors_sha256)
                if source is None:
                    raise ValueError("missing_prior_feedback_descriptors_for_target")
                # Never reuse labels or bypass dataset/identity validation.
                extra = {**source, "labels": extra["labels"]}
            if (
                not isinstance(extra, dict)
                or "feature_matrix" not in extra
                or ("adsorption_study" in extra) != ("adsorption_study" in base)
                or not ("labels" in extra or "adsorption_study" in extra)
                or extra.keys() - {"feature_matrix", "labels", "dataset", "adsorption_study"}
            ):
                raise ValueError("invalid_matrix_batch")
            if extra.get("labels") == "completed_from_study":
                if "adsorption_study" not in extra or index not in batch_round:
                    raise ValueError("completed_labels_require_study_feedback")
                extra = {**extra, "labels": _completed_study_labels(extra, batch_round[index])}
            options = {k: v for k, v in base.items() if k not in ("labels", "dataset")}
            next_batch, next_info = convert(
                {**options, **extra},
                partial_labels=partial_from is not None and index >= partial_from,
            )
            if info["spec"] != next_info["spec"]:
                raise ValueError("incompatible_matrix_batch")
            datasets.append(extra.get("dataset"))
            if rounds and index >= rounds[-1][0] and "adsorption_study" not in base:
                key = digest([next_info["matrix_sha256"], next_info["dataset_sha256"], batch["target"]])
                sources[key] = {k: extra[k] for k in ("feature_matrix", "dataset") if k in extra}
                descriptor_inputs[str(index)] = {"reuse_descriptors_sha256": key}
            batch["rows"].extend(next_batch["rows"])
            offsets.append(len(batch["rows"]))
            info["batch_hashes"].append(next_info["matrix_sha256"])
            if "study_scope" in next_info:
                _register_clean_sources(clean_owners, extra["adsorption_study"], next_info["trainable_samples"])
                info["study_batches"].append(next_info["study_scope"])
            info["trainable_samples"].extend(next_info["trainable_samples"])
            info["provenance"].extend(next_info["provenance"])
        if batches:
            info["batch_sizes"] = [end - start for start, end in pairwise([0, *offsets])]
            info["matrix_sha256"] = digest(info["batch_hashes"])
            info["dataset_sha256"] = digest(datasets)
            info["duplicate_feature_values"] = len({tuple(r["values"]) for r in batch["rows"]}) != len(
                batch["rows"]
            )
        # Verify each exact parent and its incoming rows in chronological
        # order, including status-only rounds with equal start/end offsets.
        for index, current in reversed(rounds):
            first, last = offsets[index], offsets[index + current.new_batches]
            parent = fit_request(GroupedRegression.model_validate(dict(batch, rows=batch["rows"][:first])))
            info["feedback"] = bind_feedback(
                parent, batch["rows"][first:last], info["provenance"][first:last], current,
                joint_projection=joint_projection,
            )
            info["feedback"]["partial_from"] = partial_from
        if descriptor_inputs and rounds[0][1].next_round:
            info["feedback"]["descriptor_inputs"] = descriptor_inputs
        return batch, info
    if "adsorption_study" in raw:
        study = raw["adsorption_study"]
        batch, info = convert(
            _study_request(raw, partial_labels=partial_labels), partial_labels=partial_labels
        )
        info["study_scope"] = dict(
            sha256=study["sha256"],
            parent_verified=all(o.get("parent_verified") is True for o in study["observations"]),
            scientifically_qualified=False,
        )
        return batch, info
    request = MatrixRegression.model_validate(raw)
    matrix = request.feature_matrix
    features, spec, vectors = electronic_features(matrix, request.dataset)
    labels = {r.sample_id: r for r in request.labels}
    sample_ids = set(matrix.samples)
    if len(labels) != len(request.labels) or (
        not labels
        or not labels.keys() <= sample_ids
        or (not partial_labels and labels.keys() != sample_ids)
    ):
        raise ValueError("matrix_label_id_mismatch")
    rows, provenance = [], []
    for key, src, values in zip(matrix.samples, matrix.provenance, vectors, strict=True):
        if key not in labels:
            continue
        label = labels[key]
        if label.source_sha256.lower() != src["source_sha256"].lower():
            raise ValueError(f"label_source_mismatch:{key}")
        if request.dataset:
            # electronic_features already checked the wide and long exports
            # against the source and sample metadata. Never infer from aliases.
            meta = request.dataset["sample_metadata"][key]
            inherited = {
                field: meta[field] for field in ("task_id", "parent_id")
                if field not in label.model_fields_set and meta.get(field) is not None
            }
            if inherited:
                label = MatrixLabel.model_validate({**label.model_dump(), **inherited})
            if (
                meta.get("parent_id", label.parent_id) != label.parent_id
                or label.task_id != src["task_id"]
            ):
                raise ValueError("dataset_parent_or_task_mismatch:" + key)
            if not candidate_metadata_matches(label.model_dump(), meta):
                raise ValueError("dataset_label_metadata_mismatch:" + key)
        if label.task_id is not None and label.task_id != src.get("task_id"):
            raise ValueError(f"label_task_mismatch:{key}")
        if label.parent_id is None:
            raise ValueError("matrix_label_requires_parent_id:" + key)
        row = dict(**label.model_dump(), values=values)
        if request.dataset:
            # Equality links folds, not labels: distinct calculations stay distinct.
            row.update(electronic_identity(request.dataset, src, values))
        rows.append(row)
        provenance.append(src)
    return dict(
        request.model_dump(
            exclude={
                "feature_matrix",
                "labels",
                "operation",
                "dataset",
                "additional_batches",
                "feedback",
            }
        ),
        operation="grouped_regression_v1",
        features=features,
        rows=rows,
    ), dict(
        spec=spec,
        trainable_samples=[row["sample_id"] for row in rows],
        dataset_sha256=digest(request.dataset) if request.dataset else None,
        provenance=provenance,
        matrix_sha256=digest(raw["feature_matrix"]),
        method_compatibility_verified=matrix.ml_export is not None,
        task_identity_verified=False,
        potential_bytes_verified=False,
        duplicate_feature_values=len({tuple(row["values"]) for row in rows}) < len(rows),
        source_files_reread=False,
    )
