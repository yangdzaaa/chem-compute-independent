"""Read-only local availability receipts for atomistic potential families."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chem_compute_ml.local_catalog import check_recipe_paths, file_digest, read_catalog
from chem_compute_ml.local_worker import MODEL_DISTRIBUTIONS

RECEIPT_VERSION = "chem.compute.mlip-availability.v1"
FAMILY_SPECS = {
    **{
        family: {
            "distribution": distribution,
            "worker_support": "local_worker_score_relax",
            "native_units": "eV, eV/angstrom, eV/angstrom^3 when native calculator exposes stress",
        }
        for family, distribution in MODEL_DISTRIBUTIONS.items()
        if family not in {"nequip", "allegro"}
    },
    "deepmd": {
        "distribution": "deepmd-kit",
        "worker_support": "package_only_unregistered_worker",
        "native_units": "package-defined, verify with the selected DeepMD calculator",
    },
    "nep": {
        "distribution": "calorine",
        "worker_support": "package_only_unregistered_worker",
        "native_units": "eV, eV/angstrom, eV/angstrom^3 for CPUNEP",
    },
    "nequip": {
        "distribution": MODEL_DISTRIBUTIONS["nequip"],
        "worker_support": "local_worker_score_relax_deployed_only",
        "native_units": "package-defined, verify with the selected NequIP calculator",
    },
    "allegro": {
        "distribution": MODEL_DISTRIBUTIONS["allegro"],
        "worker_support": "local_worker_score_relax_deployed_only",
        "native_units": "package-defined, verify with the selected Allegro calculator",
    },
}


_PROBE = """
import importlib.metadata as metadata
import json
import sys
versions = {}
for name in sys.argv[1:]:
    try:
        versions[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        versions[name] = None
print(json.dumps(versions))
"""


def _probe_packages(python: str, distributions: list[str]) -> dict[str, Any]:
    path = Path(python)
    if not path.is_absolute() or not path.is_file():
        return {name: {"status": "runtime_missing", "python": python} for name in distributions}
    try:
        process = subprocess.run(
            [python, "-I", "-c", _PROBE, *distributions],
            capture_output=True,
            text=True,
            check=True,
            timeout=8,
        )
        versions = json.loads(process.stdout)
        if (
            not isinstance(versions, dict) or versions.keys() != set(distributions)
            or any(version is not None and not isinstance(version, str) for version in versions.values())
        ):
            raise ValueError("invalid version metadata")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {
            name: {"status": "probe_failed", "python": python, "error": type(exc).__name__}
            for name in distributions
        }
    return {
        name: {
            "status": "installed" if version is not None else "package_missing",
            "python": python,
            "version": version,
        }
        for name, version in versions.items()
    }


def _registry_weights(registry_path: Path) -> list[dict[str, Any]]:
    if not registry_path.is_file():
        return []
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("baseline"), dict):
        return []
    rows = []
    for path, sha in payload["baseline"].items():
        candidate = Path(path)
        if (
            candidate.is_absolute() and ("models", "nep") in zip(candidate.parts, candidate.parts[1:], strict=False)
            and candidate.suffix == ".txt"
        ):
            rows.append({
                "path": path,
                "registered_sha256": sha,
                "source": "python_registry",
                "present": candidate.is_file(),
            })
    return rows


def local_mlip_availability(arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a hash-bound availability receipt without loading a potential."""
    from chem_compute_ml.mlp_fitting_data import digest

    arguments = arguments or {}
    requested = arguments.get("families", list(FAMILY_SPECS))
    if (
        not isinstance(requested, list) or not requested
        or any(not isinstance(family, str) or family not in FAMILY_SPECS for family in requested)
        or len(set(requested)) != len(requested)
    ):
        return {
            "status": "blocked",
            "code": "mlip_availability_unknown_family",
            "available_families": sorted(FAMILY_SPECS),
        }
    try:
        catalog = read_catalog()
    except (OSError, ValueError, KeyError) as exc:
        return {"status": "blocked", "code": "mlip_catalog_unavailable", "detail": str(exc)}
    by_family = {family: [] for family in requested}
    for recipe in catalog["models"].values():
        family = recipe.get("model_id")
        if family in by_family:
            item = {
                "weight_ref": recipe["weight_ref"],
                "path": recipe["weights_path"],
                "python_environment": recipe["python_environment"],
                "present": Path(recipe["weights_path"]).exists(),
                "registered_sha256": recipe.get("weights_sha256"),
            }
            try:
                check_recipe_paths(recipe)
                if arguments.get("verify_weights") and recipe.get("config_path"):
                    item["observed_config_sha256"] = file_digest(Path(recipe["config_path"]))
                    if recipe.get("config_sha256") and item["observed_config_sha256"] != recipe["config_sha256"]:
                        item["recipe_error"] = "local_model_config_sha256_mismatch"
            except (ValueError, OSError, KeyError) as exc:
                item["recipe_error"] = str(exc)
            by_family[family].append(item)
    registry = Path(os.environ.get("CHEM_MLIP_REGISTRY_PATH", Path.home() / "Python/registry/registry.json"))
    if "nep" in by_family:
        by_family["nep"].extend(_registry_weights(registry))
    if arguments.get("verify_weights"):
        for weights in by_family.values():
            for item in weights:
                if not item.get("present"):
                    continue
                try:
                    item["observed_sha256"] = file_digest(Path(item["path"]))
                    item["hash_status"] = (
                        "match" if item["observed_sha256"] == item["registered_sha256"]
                        else "mismatch"
                    )
                except OSError as exc:
                    item["hash_status"] = "probe_failed"
                    item["error"] = str(exc)
    environments = catalog.get("environments", {})
    distributions = [FAMILY_SPECS[family]["distribution"] for family in requested]
    dependencies = ["ase", "numpy", "torch"]
    if any(f in MODEL_DISTRIBUTIONS for f in requested):
        distributions = list(dict.fromkeys([*distributions, *dependencies]))
    observations = {
        env_id: _probe_packages(env.get("python") or "", distributions)
        for env_id, env in environments.items()
    }
    families = {}
    for family in requested:
        spec = FAMILY_SPECS[family]
        probes = {
            env_id: versions[spec["distribution"]] for env_id, versions in observations.items()
        }
        if family in MODEL_DISTRIBUTIONS:
            for env_id, probe in probes.items():
                if probe["status"] != "installed":
                    continue
                missing = [name for name in dependencies if observations[env_id][name]["status"] != "installed"]
                if missing:
                    probes[env_id] = {**probe, "status": "dependency_missing", "missing": missing}
        weights = by_family[family]
        for row in weights:
            if "python_environment" in row:
                probes.setdefault(row["python_environment"], {"status": "runtime_missing"})
        installed = {env for env, check in probes.items() if check["status"] == "installed"}
        available = sum(
            row["present"] and "recipe_error" not in row
            and row.get("hash_status") not in {"mismatch", "probe_failed"}
            and (
                row["python_environment"] in installed if "python_environment" in row else bool(installed)
            )
            for row in weights
        )
        families[family] = {
            **spec,
            "package": probes,
            "weights": weights,
            "weight_count": len(weights),
            "present_weight_count": sum(row["present"] for row in weights),
            "weight_and_package_count": available,
            "availability": (
                "weights_and_runtime" if available else "runtime_only" if installed
                else "unknown" if any(check["status"] == "probe_failed" for check in probes.values())
                else "unavailable"
            ),
            "scientific_qualification": "not_assessed",
        }
    receipt = {
        "status": "ok",
        "publication_ready": False,
        "schema_version": RECEIPT_VERSION,
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "execution_site": "local",
        "families": families,
        "resources": {
            "cpu_count": os.cpu_count(),
            "device_policy": "cpu_only_probe",
            "gpu_probe": "not_requested",
        },
        "source": {
            "catalog_path": catalog.get("config_path"),
            "handoff_path": catalog.get("handoff_path"),
            "nep_registry_path": str(registry) if "nep" in by_family else None,
            "weights_are_read_only": True,
        },
        "evidence_boundary": (
            "availability, package and hash checks only. No model load, prediction, dynamics, "
            "training or scientific qualification."
        ),
    }
    return {**receipt, "receipt_sha256": digest(receipt)}
