"""Native prediction-only artifacts for CPU numeric gradient boosting."""

import json
import os
import subprocess
import sys
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from chem_compute_core import local_process

FORMATS = {
    "xgboost": "xgboost_json",
    "lightgbm": "lightgbm_text",
    "catboost": "catboost_json",
}
MAX_MODEL_BYTES = 32 * 1024 * 1024
NATIVE_REPLAY_TIMEOUT_SECONDS = 120


def export_booster(model, family):
    if family == "xgboost":
        payload = bytes(model.get_booster().save_raw(raw_format="json")).decode()
    elif family == "lightgbm":
        payload = model.booster_.model_to_string()
    else:
        with TemporaryDirectory(prefix="chem-boost-") as directory:
            path = Path(directory) / "model.json"
            model.save_model(str(path), format="json")
            if path.stat().st_size > MAX_MODEL_BYTES:
                raise ValueError("native_model_exceeds_size_limit")
            data = json.loads(path.read_text())
        # These identifiers are generated on each fit and have no prediction semantics.
        for key in ("model_guid", "train_finish_time"):
            data.get("model_info", {}).pop(key, None)
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    if len(payload.encode()) > MAX_MODEL_BYTES:
        raise ValueError("native_model_exceeds_size_limit")
    return payload


def booster_version(family):
    if family not in FORMATS:
        raise ValueError("unknown_native_model_family")
    from importlib.metadata import PackageNotFoundError

    try:
        return version(family)
    except PackageNotFoundError as exc:
        raise ValueError(f"model_family_unavailable:{family}") from exc


def _check_header(family, payload):
    if family == "lightgbm":
        header = dict(
            line.split("=", 1) for line in payload.split("\n\n", 1)[0].splitlines() if "=" in line
        )
        if (
            not payload.startswith("tree\n")
            or header.get("num_class") != "1"
            or header.get("num_tree_per_iteration") != "1"
            or not header.get("objective", "").startswith("regression")
        ):
            raise ValueError("invalid_lightgbm_regression_header")
        return
    obj = json.loads(payload)
    if not isinstance(obj, dict):
        raise ValueError("invalid_native_model_json")
    if family == "xgboost":
        learner = obj.get("learner", {})
        if (
            learner.get("objective", {}).get("name") != "reg:squarederror"
            or learner.get("gradient_booster", {}).get("name") != "gbtree"
            or learner.get("learner_model_param", {}).get("num_class") != "0"
            or learner.get("learner_model_param", {}).get("num_target") != "1"
            or any(t != "float" for t in learner.get("feature_types", []))
        ):
            raise ValueError("invalid_xgboost_regression_header")
    else:
        infos = obj.get("features_info", {})
        if (
            not isinstance(obj.get("oblivious_trees"), list)
            or any(key != "float_features" and value for key, value in infos.items())
            or obj.get("model_info", {}).get("params", {}).get("loss_function", {}).get("type")
            != "RMSE"
        ):
            raise ValueError("invalid_catboost_regression_header")
        return obj


def _restore_catboost_values(model, data):
    import numpy as np

    # CatBoost 1.2.10's JSON reader can change binary64 leaf values by one ULP
    # even when its writer's decimal strings round-trip through Python.
    # Restore them with CatBoost's public numeric setter for both scores and SHAP.
    trees = data["oblivious_trees"]
    counts = model.get_tree_leaf_counts()
    if len(trees) != len(counts):
        raise ValueError("invalid_catboost_leaf_values")
    leaves = []
    for tree, count in zip(trees, counts, strict=True):
        values = tree["leaf_values"]
        if len(values) != count or any(type(v) not in (int, float) or not isfinite(v) for v in values):
            raise ValueError("invalid_catboost_leaf_values")
        leaves.extend(values)
    scale, bias = data["scale_and_bias"]
    (intercept,) = bias
    if any(type(v) not in (int, float) or not isfinite(v) for v in (scale, intercept)):
        raise ValueError("invalid_catboost_scale_and_bias")
    model.set_leaf_values(np.asarray(leaves, dtype=np.float64))
    model.set_scale_and_bias(scale, intercept)


def load_booster(family, payload, *, columns):
    """Load bytes made by this exporter, after the caller checks its trusted digest."""
    if not isinstance(payload, str) or not payload or len(payload.encode()) > MAX_MODEL_BYTES:
        raise ValueError("invalid_native_model_payload")
    try:
        document = _check_header(family, payload)
    except (AttributeError, TypeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("invalid_native_model_payload") from exc
    try:
        if family == "xgboost":
            from xgboost import Booster

            model = Booster(params={"nthread": 1, "device": "cpu"})
            model.load_model(bytearray(payload.encode()))
            model.set_param({"nthread": 1, "device": "cpu"})
            width = model.num_features()
        elif family == "lightgbm":
            from lightgbm import Booster

            model = Booster(model_str=payload)
            width = model.num_feature()
        else:
            from catboost import CatBoostRegressor

            with TemporaryDirectory(prefix="chem-boost-") as directory:
                path = Path(directory) / "model.json"
                path.write_text(payload)
                model = CatBoostRegressor().load_model(str(path), format="json")
            _restore_catboost_values(model, document)
            width = len(model.feature_names_)
    except (ImportError, OSError) as exc:
        raise ValueError(f"model_family_unavailable:{family}") from exc
    except Exception as exc:
        # All three backends raise their own exception classes on parse errors.
        raise ValueError(f"invalid_native_model:{family}") from exc
    if width != columns:
        raise ValueError("native_model_feature_count_mismatch")
    return model


def score_booster(model, family, values, *, contributions=False):
    if family == "xgboost":
        from xgboost import DMatrix

        return model.predict(
            DMatrix(values, nthread=1), pred_contribs=contributions, validate_features=False
        )
    if family == "lightgbm":
        return model.predict(values, pred_contrib=contributions, num_threads=1)
    if contributions:
        from catboost import Pool

        return model.get_feature_importance(Pool(values), type="ShapValues", thread_count=1)
    return model.predict(values, prediction_type="RawFormulaVal", thread_count=1)


def check_booster(model, family, payload, values):
    import numpy as np

    restored = load_booster(family, payload, columns=values.shape[1])
    before = model.predict(values)
    after = score_booster(restored, family, values)
    if not np.isfinite(after).all() or not np.array_equal(before, after):
        raise ValueError(f"native_model_reload_drift:{family}")
    return dict(
        identical_predictions=True,
        checked_rows=len(values),
        format=FORMATS[family],
        preprocessing="ordered selected columns in declared units",
        persisted=False,
    )


def replay_booster(family, payload, values, local_rows):
    """Run the native loader and predictor outside the MCP process."""
    env = local_process.local_science_environment(1)
    roots = [Path(__file__).resolve().parents[1], Path(local_process.__file__).resolve().parents[1]]
    env["PYTHONPATH"] = os.pathsep.join(
        [*(str(root) for root in roots), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
    )
    request = dict(family=family, payload=payload, values=values.tolist(), local_rows=local_rows)
    temp_root = env.get("CHEM_COMPUTE_EVIDENCE_ROOT")
    if temp_root is not None:
        root = Path(temp_root)
        if not root.is_absolute() or root.is_symlink():
            raise ValueError("native_model_worker_evidence_root_invalid")
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError("native_model_worker_evidence_root_invalid") from exc
    try:
        with TemporaryDirectory(prefix="chem-boost-replay-", dir=temp_root) as directory:
            run = local_process.run_local_process(
                [sys.executable, "-m", "chem_compute_ml.portable_boosting"],
                input_text=json.dumps(request, allow_nan=False),
                timeout=NATIVE_REPLAY_TIMEOUT_SECONDS,
                cwd=Path(directory),
                env=env,
            )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"native_model_worker_timeout:{family}") from exc
    if run.returncode:
        raise ValueError(f"native_model_worker_failed:{family}:exit={run.returncode}")
    try:
        response = json.loads(run.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"native_model_worker_invalid_response:{family}") from exc
    if "error" in response:
        raise ValueError(response["error"])
    return response["predictions"], response["contributions"]


def _run_worker():
    import numpy as np

    request = json.load(sys.stdin)
    family = request["family"]
    values = np.asarray(request["values"], dtype=float)
    rows = request["local_rows"]
    try:
        model = load_booster(family, request["payload"], columns=values.shape[1])
        predictions = np.asarray(score_booster(model, family, values))
        contributions = np.asarray(
            score_booster(model, family, values[rows], contributions=True) if rows else []
        )
        if not np.isfinite(predictions).all() or not np.isfinite(contributions).all():
            raise ValueError("nonfinite_native_model_output")
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        response = {"error": str(exc)[:250]}
    else:
        response = dict(predictions=predictions.tolist(), contributions=contributions.tolist())
    print(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    _run_worker()
