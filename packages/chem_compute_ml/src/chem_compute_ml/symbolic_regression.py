"""Bounded PySR searches and a data-only evaluator with independent unit checks."""

import ast
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

from chem_compute_core import local_process

DIMENSIONLESS = (0, 0, 0, 0)
# Represent energy, length, time and temperature in internally consistent units.
# There is one scale per basis quantity. Inputs are never implicitly converted.
UNITS = {
    "1": DIMENSIONLESS, "dimensionless": DIMENSIONLESS,
    "states": DIMENSIONLESS, "states/eV": (-1, 0, 0, 0),
    "eV": (1, 0, 0, 0),
    "Å": (0, 1, 0, 0), "angstrom": (0, 1, 0, 0),
    "s": (0, 0, 1, 0), "K": (0, 0, 0, 1),
    "eV/Å": (1, -1, 0, 0), "eV/angstrom": (1, -1, 0, 0),
    "Å^2": (0, 2, 0, 0), "angstrom^2": (0, 2, 0, 0),
}
JULIA_BASE = ("kg*m^2/s^2", "m", "s", "K")


def _units(columns):
    try:
        return [UNITS[column.unit] for column in columns]
    except KeyError as exc:
        raise ValueError(f"unsupported_symbolic_unit:{exc.args[0]}") from exc


def _julia_unit(dimension):
    terms = [f"({name})^{power}" for name, power in zip(JULIA_BASE, dimension, strict=True) if power]
    return "*".join(terms) or "1"


def _offline_runtime():
    def configured_path(key):
        path = Path(os.environ.get(key, ""))
        if not path.is_absolute() or not path.exists():
            raise ValueError("pysr_requires_configured_offline_julia")
        return path

    if os.environ.get("PYTHON_JULIAPKG_OFFLINE", "").lower() not in ("yes", "true", "1"):
        raise ValueError("pysr_requires_configured_offline_julia")
    exe = configured_path("PYTHON_JULIAPKG_EXE")
    project = configured_path("PYTHON_JULIAPKG_PROJECT")
    if not exe.is_file() or not os.access(exe, os.X_OK) or not (project / "Manifest.toml").is_file():
        raise ValueError("pysr_requires_configured_offline_julia")
    manifest = (project / "Manifest.toml").read_bytes()
    data = tomllib.loads(manifest.decode())
    regression = data.get("deps", {}).get("SymbolicRegression", [])
    if len(regression) != 1 or not data.get("julia_version") or not regression[0].get("version"):
        raise ValueError("pysr_requires_pinned_symbolic_regression")
    root = configured_path("CHEM_COMPUTE_EVIDENCE_ROOT").resolve()
    if not root.is_dir() or any((parent / ".git").exists() for parent in (root, *root.parents)):
        raise ValueError("pysr_requires_external_evidence_root")
    try:
        pysr_version = version("pysr")
    except PackageNotFoundError as exc:
        raise ValueError("model_family_unavailable:pysr") from exc
    return root, dict(
        julia=data["julia_version"], symbolic_regression_jl=regression[0]["version"],
        julia_manifest_sha256=hashlib.sha256(manifest).hexdigest(), pysr=pysr_version,
    )


def run_symbolic_worker(batch, matrix_spec, *, include_test_predictions=False):
    """Keep Julia initialization on the child main thread and isolate native errors."""
    _units([*batch.features, batch.target])
    if len(set(batch.symbolic.operators)) != len(batch.symbolic.operators):
        raise ValueError("duplicate_symbolic_operator")
    root, _ = _offline_runtime()
    with TemporaryDirectory(dir=root, prefix="symbolic-worker-") as directory:
        work = Path(directory)
        request = work / "request.json"
        request.write_text(json.dumps(dict(
            request=batch.model_dump(mode="json"), matrix_spec=matrix_spec,
            include_test_predictions=include_test_predictions,
        ), allow_nan=False))
        env = local_process.local_science_environment(1)
        source = str(Path(__file__).resolve().parents[1])
        core = str(Path(local_process.__file__).resolve().parents[1])
        paths = [source, core, *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
        env["PYTHONPATH"] = os.pathsep.join(paths)
        env.update(CHEM_COMPUTE_EVIDENCE_ROOT=str(work), JULIA_NUM_THREADS="1")
        try:
            run = local_process.run_local_process(
                [sys.executable, "-m", "chem_compute_ml.symbolic_regression"],
                cwd=work, timeout=300, env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("pysr_worker_timeout") from exc
        response = work / "response.json"
        if run.returncode or not response.is_file():
            raise ValueError(f"pysr_worker_failed:exit={run.returncode}")
        record = json.loads(response.read_text())
        if "error" in record:
            raise ValueError(record["error"])
        return record["result"]


def _formula(expression: str, names: dict[str, int]) -> list[object]:
    """Parse PySR's stored equation without algebraic simplification across poles."""
    def node(tree: ast.AST) -> list[object]:
        if isinstance(tree, ast.Name) and tree.id in names:
            return ["column", names[tree.id]]
        if isinstance(tree, ast.Constant) and isinstance(tree.value, (int, float)) and not isinstance(tree.value, bool):
            return ["constant", float(tree.value)]
        if isinstance(tree, ast.UnaryOp):
            if isinstance(tree.op, ast.UAdd):
                return node(tree.operand)
            if isinstance(tree.op, ast.USub):
                return ["product", ["constant", -1.0], node(tree.operand)]
        if isinstance(tree, ast.BinOp):
            left, right = node(tree.left), node(tree.right)
            if isinstance(tree.op, ast.Add):
                return ["sum", left, right]
            if isinstance(tree.op, ast.Sub):
                return ["sum", left, ["product", ["constant", -1.0], right]]
            if isinstance(tree.op, ast.Mult):
                return ["product", left, right]
            if isinstance(tree.op, ast.Div):
                return ["product", left, ["power", right, -1]]
        raise ValueError("unsupported_symbolic_expression")

    try:
        return node(ast.parse(expression, mode="eval").body)
    except (SyntaxError, OverflowError) as exc:
        raise ValueError("unsupported_symbolic_expression") from exc


def check_displayed_formula(family: str, report: object, selected_names: list[str], target_unit: str) -> None:
    """A pinned digest alone does not bind displayed aliases and units to the executable tree."""
    if (
        not isinstance(report, dict) or report.get("selected_columns") != selected_names
        or report.get("unit") != target_unit
    ):
        raise ValueError("symbolic_report_mismatch")
    expression = report.get("expression")
    if (
        not isinstance(expression, str) or not 0 < len(expression) <= 512
        or not expression.isascii() or "#" in expression
    ):
        raise ValueError("symbolic_report_mismatch")
    expected = report.get("formula")
    if family == "sissopp":
        # The native descriptor has its own slope/offset wrapper. Older exports
        # printed 16 significant digits; never score using rounded display text.
        offset = None
        match expected:
            case ["sum", ["constant", intercept], product]:
                offset, expected = intercept, product
        match expected:
            case ["product", ["constant", slope], descriptor]:
                expected = descriptor
            case _:
                raise ValueError("symbolic_report_mismatch")
        if type(slope) not in (int, float) or (offset is not None and type(offset) not in (int, float)):
            raise ValueError("symbolic_report_mismatch")
        for precision in (17, 16):
            prefix = "" if offset is None else f"{offset:.{precision}g} + "
            prefix += f"{slope:.{precision}g} * ("
            if expression.startswith(prefix) and expression.endswith(")"):
                expression = expression[len(prefix):-1]
                break
        else:
            raise ValueError("symbolic_report_mismatch")
    symbols = {f"x{i}": i for i in range(len(selected_names))}
    if _formula(expression, symbols) != expected:
        raise ValueError("symbolic_report_mismatch")


def evaluate_formula(formula, values, features, target):
    """Interpret only allowed JSON nodes and prove dimensional consistency before use."""
    from math import isfinite

    import numpy as np

    units = _units(features)
    size = 0

    def visit(node, depth=0):
        nonlocal size
        size += 1
        if not isinstance(node, list) or not node or depth > 20 or size > 128:
            raise ValueError("invalid_symbolic_formula")
        tag, *args = node
        if tag == "column" and len(args) == 1 and type(args[0]) is int and 0 <= args[0] < len(units):
            return values[:, args[0]], units[args[0]]
        if tag == "constant" and len(args) == 1 and type(args[0]) in (int, float) and isfinite(args[0]):
            # Keep scalar-only subexpressions under the same floating-point
            # error policy as array operations.
            return np.float64(args[0]), DIMENSIONLESS
        if tag == "power" and len(args) == 2 and type(args[1]) is int and -15 <= args[1] <= 15:
            base, unit = visit(args[0], depth + 1)
            return np.power(base, args[1]), tuple(d * args[1] for d in unit)
        if tag in ("sum", "product") and 2 <= len(args) <= 16:
            result, unit = visit(args[0], depth + 1)
            for child in args[1:]:
                value, dimension = visit(child, depth + 1)
                if tag == "sum":
                    if unit != dimension:
                        raise ValueError("symbolic_addition_dimension_mismatch")
                    result = result + value
                else:
                    result = result * value
                    unit = tuple(a + b for a, b in zip(unit, dimension, strict=True))
            return result, unit
        raise ValueError("invalid_symbolic_formula")

    # A subsequent reciprocal can turn an intermediate infinity back into
    # zero, e.g. 1 / (1 / x) at x = 0. Preserve the stored formula's domain.
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            values = np.asarray(values, dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("nonfinite_symbolic_prediction")
            response, dimension = visit(formula)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("nonfinite_symbolic_prediction") from exc
    if dimension != _units([target])[0]:
        raise ValueError("symbolic_target_dimension_mismatch")
    predictions = np.broadcast_to(np.asarray(response, dtype=float), (len(values),))
    if not np.isfinite(predictions).all():
        raise ValueError("nonfinite_symbolic_prediction")
    return predictions


class SymbolicRegressor:
    def __init__(self, batch):
        self.options = batch.symbolic
        if len(set(self.options.operators)) != len(self.options.operators):
            raise ValueError("duplicate_symbolic_operator")
        self.columns = batch.features
        self.target = batch.target
        _units([*self.columns, self.target])
        self.seed = batch.seed
        self.root, self.runtime = _offline_runtime()

    def get_params(self):
        return self.options.model_dump()

    def fit_selected(self, values, labels, selected):
        import numpy as np

        try:
            from pysr import PySRRegressor
        except (ImportError, OSError) as exc:
            raise ValueError("model_family_unavailable:pysr") from exc

        self.selected = [self.columns[i] for i in selected]
        symbols = {f"x{i}": i for i in range(len(selected))}
        with TemporaryDirectory(dir=self.root, prefix="pysr-") as work:
            model = PySRRegressor(
                binary_operators=self.options.operators, niterations=self.options.iterations,
                maxsize=self.options.max_complexity, precision=64, parallelism="serial",
                deterministic=True, random_state=self.seed, progress=False, verbosity=0,
                dimensionless_constants_only=True, timeout_in_seconds=30,
                populations=4, population_size=24, ncycles_per_iteration=60,
                output_directory=work,
            )
            model.fit(
                values, labels, variable_names=list(symbols),
                X_units=[_julia_unit(unit) for unit in _units(self.selected)],
                y_units=_julia_unit(_units([self.target])[0]),
            )
            verified = []
            for i, row in enumerate(model.equations_.itertuples()):
                expression = row.equation
                try:
                    formula = _formula(expression, symbols)
                    predictions = evaluate_formula(formula, values, self.selected, self.target)
                except ValueError:
                    continue
                backend = model.predict(values, index=i)
                if not np.allclose(backend, predictions, rtol=1e-10, atol=1e-10):
                    continue
                rmse = float(np.sqrt(np.mean((predictions - labels) ** 2)))
                if np.isfinite(rmse):
                    verified.append((rmse, int(row.complexity), formula, expression))
        if not verified:
            raise ValueError("no_dimensionally_valid_symbolic_equation")
        window = min(item[0] for item in verified) + self.options.training_rmse_tolerance
        rmse, complexity, self.formula, expression = min(
            (item for item in verified if item[0] <= window),
            key=lambda item: (item[1], item[0], item[3]),
        )
        self.report = dict(
            formula=self.formula, expression=expression, complexity=complexity, training_rmse=rmse,
            training_verified_equations=len(verified), selected_columns=[c.name for c in self.selected],
            unit=self.target.unit, runtime=self.runtime,
            scope="Training-only complexity selection and numerical equation verification.",
        )

    def predict(self, values):
        return evaluate_formula(self.formula, values, self.selected, self.target)


def _run_worker():
    raw = json.loads(Path("request.json").read_text())
    try:
        from pysr import PySRRegressor  # noqa: F401  Initialize Julia before numeric libraries.

        from chem_compute_ml.grouped_regression import grouped_regression

        result = grouped_regression(
            raw["request"], matrix_spec=raw["matrix_spec"], _symbolic_worker=True,
            include_test_predictions=raw["include_test_predictions"],
        )
    except (ImportError, OSError, ValueError) as exc:
        record = {"error": str(exc)[:500]}
    else:
        record = {"result": result}
    Path("response.json").write_text(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    _run_worker()
