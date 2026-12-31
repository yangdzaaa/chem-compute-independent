"""Fit a one-descriptor numeric regression with a pinned SISSO++ executable."""

import ast
import csv
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from chem_compute_core import local_process
from chem_compute_ml.symbolic_regression import DIMENSIONLESS, _formula, _units, evaluate_formula

SISSOPP_VERSION = "1.2.6"
SISSOPP_COMMIT = "fafd8a11e04241c5f1361dee5876ae3f84defcab"
_OPERATORS = {"+": "add", "-": "sub", "*": "mult", "/": "div"}
_BASE_UNITS = ("eV", "Angstrom", "second", "kelvin")
_MAX_REPORT_BYTES = 2 * 1024 * 1024


def _configured_runtime():
    exe = Path(os.environ.get("CHEM_COMPUTE_SISSOPP_EXECUTABLE", ""))
    expected = os.environ.get("CHEM_COMPUTE_SISSOPP_SHA256", "")
    if not exe.is_absolute() or not exe.is_file() or not os.access(exe, os.X_OK) or not expected:
        raise ValueError("sissopp_requires_pinned_local_executable")
    exe = exe.resolve()
    with exe.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError("sissopp_executable_digest_mismatch")
    raw_root = Path(os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT", ""))
    root = raw_root.resolve()
    if not raw_root.is_absolute() or not root.is_dir() or any(
        (parent / ".git").exists() for parent in (root, *root.parents)
    ):
        raise ValueError("sissopp_requires_external_evidence_root")
    return exe, root, dict(sissopp=SISSOPP_VERSION, commit=SISSOPP_COMMIT, executable_sha256=actual)


def _header(name, dimension):
    terms = [f"{unit}^{power}" for unit, power in zip(_BASE_UNITS, dimension, strict=True) if power]
    return name + (" (" + "*".join(terms) + ")" if terms else "")


def _read_model(path, symbols, labels, fit_intercept):
    import numpy as np

    size = path.stat().st_size
    if not 0 < size <= _MAX_REPORT_BYTES:
        raise ValueError("invalid_sissopp_model_size")
    output = path.read_bytes()
    lines = output.decode().splitlines()
    try:
        index = lines.index("# Feature Rung, Units, and Expressions")
        expr = lines[index + 1].split(";")[4].strip()
        if not expr or len(expr) > 400:
            raise ValueError("invalid_sissopp_expression")
        coeff_line = lines.index("# Coefficients") + 2
        task, *coeffs, empty = [part.strip() for part in lines[coeff_line].split(",")]
        if task != "# all" or empty or len(coeffs) != 1 + fit_intercept:
            raise ValueError("invalid_sissopp_coefficients")
        slope = float(coeffs[0])
        tree = ["product", ["constant", slope], _formula(expr, symbols)]
        expression = f"{slope:.16g} * ({expr})"
        complexity = 2 + sum(isinstance(node, (ast.Name, ast.BinOp)) for node in ast.walk(
            ast.parse(expr, mode="eval")
        ))
        if fit_intercept:
            offset = float(coeffs[1])
            tree = ["sum", ["constant", offset], tree]
            expression = f"{offset:.16g} + {expression}"
            complexity += 2
        head = next(i for i, line in enumerate(lines) if line.startswith("# Sample ID"))
        records = list(csv.reader(lines[head + 1 :], skipinitialspace=True))
        if len(records) != len(labels):
            raise ValueError("sissopp_training_output_count_mismatch")
        expected, predicted = [], []
        for i, record in enumerate(records):
            if len(record) != 4 or record[0].strip() != f"sample{i}":
                raise ValueError("sissopp_training_output_identity_mismatch")
            expected.append(float(record[1]))
            predicted.append(float(record[2]))
    except (ValueError, StopIteration, IndexError) as exc:
        raise ValueError(f"invalid_sissopp_model_output:{exc}") from exc
    if not np.allclose(expected, labels, rtol=2e-14, atol=1e-14):
        raise ValueError("sissopp_training_output_label_mismatch")
    return tree, expression, complexity, np.asarray(predicted), hashlib.sha256(output).hexdigest()


def _validate(batch):
    target_unit = _units([batch.target])[0]
    _units(batch.features)
    if batch.sissopp.fit_intercept and target_unit != DIMENSIONLESS:
        raise ValueError("sissopp_fitted_intercept_requires_dimensionless_target")
    if len(set(batch.sissopp.operators)) != len(batch.sissopp.operators):
        raise ValueError("duplicate_symbolic_operator")
    if batch.sissopp.max_models > batch.sissopp.sis_features:
        raise ValueError("sissopp_max_models_exceeds_sis_features")


def _native_inputs(options, columns, target, values, labels):
    if options.max_rung == 2 and len(columns) > 6:
        raise ValueError("sissopp_rung_two_requires_at_most_six_features")
    symbols = {f"x{i}": i for i in range(len(columns))}
    settings = dict(
        data_file="training.csv", property_key="y", desc_dim=1, n_sis_select=options.sis_features,
        max_rung=options.max_rung, n_residual=1, n_models_store=options.max_models,
        calc_type="regression", fix_intercept=not options.fit_intercept,
        override_n_sis_select=True,
        opset=[_OPERATORS[op] for op in options.operators],
    )
    header = [_header("y", _units([target])[0]), *(
        _header(key, unit) for key, unit in zip(symbols, _units(columns), strict=True)
    )]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["# Material", *header])
    for i, (row, label) in enumerate(zip(values, labels, strict=True)):
        writer.writerow([f"sample{i}", label, *row])
    files = {"training.csv": stream.getvalue(), "sisso.json": json.dumps(settings)}
    return symbols, settings, files


def inspect_inputs(batch, inspection, rows, selected, values, labels, dataset_version):
    """Reuse exactly the checked partition, feature order and bytes passed to the native executable."""
    _validate(batch)
    columns = [batch.features[i] for i in selected]
    symbols, settings, files = _native_inputs(batch.sissopp, columns, batch.target, values, labels)
    positions = {r.sample_id: i for i, r in enumerate(batch.rows)}
    row_map = [
        dict(native_id=f"sample{i}", request_index=positions[row.sample_id], sample_id=row.sample_id,
             parent_id=row.parent_id, material_id=row.material_id)
        for i, row in enumerate(rows)
    ]
    manifest = dict(
        partition=inspection.partition, training_rows=len(rows), target=batch.target.model_dump(),
        columns={key: dict(request_index=j, **batch.features[j].model_dump())
                 for key, j in zip(symbols, selected, strict=True)},
        file_sha256={name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()},
        row_map_sha256=hashlib.sha256(json.dumps(row_map, sort_keys=True).encode()).hexdigest(),
    )
    result = dict(
        **manifest, input_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        native_settings=settings, dataset_version=dataset_version, expected_version=SISSOPP_VERSION,
        training_executed=False, external_run_verified=False,
    )
    if inspection.include_inputs:
        result.update(files=files, row_map=row_map)
    return result


class SissoppRegressor:
    def __init__(self, batch):
        self.options = batch.sissopp
        self.columns = batch.features
        self.target = batch.target
        _validate(batch)
        self.exe, self.root, self.runtime = _configured_runtime()

    def get_params(self):
        return self.options.model_dump()

    def fit_selected(self, values, labels, selected):
        import numpy as np

        self.selected = [self.columns[i] for i in selected]
        symbols, settings, files = _native_inputs(self.options, self.selected, self.target, values, labels)
        with TemporaryDirectory(prefix="sissopp-fit-", dir=self.root) as directory:
            work = Path(directory)
            for name, text in files.items():
                (work / name).write_bytes(text.encode())
            env = local_process.local_science_environment(1)
            try:
                run = local_process.run_local_process(
                    [str(self.exe), "sisso.json"], cwd=work, timeout=30, env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError("sissopp_worker_timeout") from exc
            if run.returncode:
                raise ValueError(f"sissopp_worker_failed:exit={run.returncode}")
            if f"Commit: {SISSOPP_COMMIT}" not in run.stdout.splitlines():
                raise ValueError("sissopp_backend_commit_mismatch")
            outputs = sorted((work / "models").glob("train_dim_1_model_*.dat"))
            if not 0 < len(outputs) <= self.options.max_models:
                raise ValueError("sissopp_missing_or_unexpected_model_reports")
            verified = []
            for path in outputs:
                formula, expression, complexity, native, digest = _read_model(
                    path, symbols, labels, self.options.fit_intercept,
                )
                try:
                    predictions = evaluate_formula(formula, values, self.selected, self.target)
                except ValueError as exc:
                    if str(exc).startswith(("symbolic_addition_dimension", "symbolic_target_dimension")):
                        continue
                    raise
                if not np.allclose(native, predictions, rtol=1e-10, atol=1e-12):
                    raise ValueError("sissopp_formula_native_prediction_mismatch")
                rmse = float(np.sqrt(np.mean((predictions - labels) ** 2)))
                if np.isfinite(rmse):
                    verified.append((rmse, complexity, expression, formula, digest))
        if not verified:
            raise ValueError("no_dimensionally_valid_sissopp_descriptor")
        limit = min(row[0] for row in verified) + self.options.training_rmse_tolerance
        rmse, complexity, expression, self.formula, digest = min(
            (row for row in verified if row[0] <= limit), key=lambda row: (row[1], row[0], row[2])
        )
        self.report = dict(
            formula=self.formula, expression=expression, complexity=complexity, training_rmse=rmse,
            training_verified_equations=len(verified), searched_models=len(outputs),
            selected_columns=[column.name for column in self.selected], unit=self.target.unit,
            runtime=self.runtime, native_report_sha256=digest, native_settings=settings,
            scope="One-descriptor native SISSO++ search. Same-unit descriptor and independent formula replay.",
        )

    def predict(self, values):
        return evaluate_formula(self.formula, values, self.selected, self.target)
