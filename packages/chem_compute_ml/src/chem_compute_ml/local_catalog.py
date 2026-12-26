"""Read installed model facts and select explicit, versioned local inference recipes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from chem_compute_core.local_installation import read_local_installation

ROUTING_VERSION = "chem.local-model-routing.v1"


def file_digest(path: Path) -> str:
    if path.is_file():
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(item.relative_to(path).as_posix().encode() + b"\0")
            with item.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def read_catalog() -> dict[str, Any]:
    path, config, facts = read_local_installation()
    handoff_path = Path(config["handoff_path"])
    environments = {entry["id"]: entry for entry in facts["environments"]}
    models = {}
    for item in facts["models"]:
        family = "aimnet2" if item["family"] == "aimnet" else item["family"]
        variant = item.get("subfamily", "generic")
        if family == "orb":
            variant = "orbmol" if item["id"] == "orbmol-v2" else "orb_v3"
        if family == "upet":
            variant = "pet_mad" if item["id"].startswith("pet-mad") else "pet_oam"
        heads = [head for group in item.get("model_heads", []) for head in group]
        models[item["id"]] = {
            "weight_ref": item["id"],
            "model_id": family,
            "variant": variant,
            "weights_path": item["weight_path"],
            "weights_sha256": item["weight_sha256"],
            "model_argument": item.get("model_argument", item["weight_path"]),
            "python_environment": item["environment"],
            "dtype": "float32" if family in {"upet", "aimnet2"} else "float64",
            "head": "omat_pbe" if "omat_pbe" in heads else None,
            "available_heads": heads,
            "ensemble_member": item.get("ensemble_member", 0),
            "config_path": item.get("config_path"),
            "config_sha256": config.get("config_sha256", {}).get(item["id"]),
            "metadata": item.get("artifact_metadata", {}),
            "installation_receipt": item["installation_receipt"],
        }
    for item in config.get("models", []):
        models[item["weight_ref"]] = dict(item)
    # One missing environment must not hide the other registered models.
    # Leave the binding unavailable instead of resolving Python on PATH.
    for entry in models.values():
        entry["python"] = environments.get(entry["python_environment"], {}).get("python") or ""
    return {
        "routing_version": ROUTING_VERSION,
        "models": models,
        "environments": environments,
        "native_tools": facts["native_tools"],
        "handoff_path": str(handoff_path),
        "config_path": str(path),
    }


def select_local_model(
    arguments: dict[str, Any], *, symbols: Any = None, pbc: Any = None, catalog=None,
) -> dict[str, Any]:
    if catalog is None:
        catalog = read_catalog()
    reference = arguments.get("weight_ref")
    if reference is not None and (not isinstance(reference, str) or not reference.strip()):
        raise ValueError("local_weight_ref_empty")
    model = arguments.get("model") or arguments.get("model_id")
    model = {"aimnet": "aimnet2", "m3gnet": "matgl"}.get(str(model), model)
    task = str(arguments.get("task") or "").lower()
    kind = arguments.get("system_kind")
    if pbc is not None:
        kind = "material" if any(pbc) else "molecule"
    if not kind and not reference:
        raise ValueError("local_selection_requires_system_kind_or_structure")
    charge, multiplicity = arguments.get("charge"), arguments.get("multiplicity")
    external_field = arguments.get("external_field", [0.0, 0.0, 0.0])
    if (
        not isinstance(external_field, (list, tuple)) or len(external_field) != 3
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in external_field)
    ):
        raise ValueError("local_external_field_invalid")
    magnetic_state = arguments.get("magnetic_state")
    if reference:
        reason = "explicit_weight_ref"
    elif kind == "molecule":
        if charge is None or multiplicity is None:
            raise ValueError("molecule_charge_and_multiplicity_required")
        if symbols and "Pd" in symbols and model in {None, "aimnet2"}:
            if arguments.get("solvent_reference") != "cpcm_thf":
                raise ValueError("aimnet2_pd_requires_solvent_reference_cpcm_thf")
            reference = "aimnet2-pd-0"
        elif model == "orb":
            reference = "orbmol-v2"
        elif model == "mace":
            reference = "mace/omol-full"
        elif model == "upet":
            reference = "pet-mad-m-v1.6.0"
        elif model not in {None, "aimnet2"}:
            raise ValueError("selected_model_has_no_molecular_default")
        elif symbols and not set(symbols) <= {
            "H",
            "B",
            "C",
            "N",
            "O",
            "F",
            "Si",
            "P",
            "S",
            "Cl",
            "As",
            "Se",
            "Br",
            "I",
        }:
            reference = "orbmol-v2"
        elif multiplicity > 1:
            reference = "aimnet2-nse-0"
        elif arguments.get("purpose") == "reaction":
            reference = (
                "aimnet2-rxn-0"
                if charge == 0 and symbols and set(symbols) <= {"H", "C", "N", "O"}
                else "aimnet2-nse-0"
            )
        elif arguments.get("reference_level") == "b97-3c" or "noncovalent" in task:
            reference = "aimnet2-2025-0"
        else:
            reference = "aimnet2-0"
        reason = "molecular_elements_charge_spin_and_purpose"
    else:
        defaults = {
            "orb": "orb-v3",
            "upet": "pet-oam-l-v0.1.1",
            "chgnet": "chgnet-r2scan",
            "sevennet": "7net-omni-i12",
            "mattersim": "mattersim-v1.0.0-5M",
            "matgl": "m3gnet-mp-2021.2.8-pes",
        }
        if model in {"nequip", "allegro"}:
            raise ValueError("local_deployed_model_requires_explicit_weight_ref")
        if model and model not in {"mace", *defaults}:
            raise ValueError("selected_model_has_no_material_default")
        reference_level = arguments.get("reference_level")
        if model == "chgnet" and reference_level is not None:
            # A CHGNet family default is R2SCAN. Respect an explicit reference
            # request rather than silently returning that different checkpoint.
            chgnet_references = {
                "pbe": "chgnet-0.3.0",
                "r2scan": "chgnet-r2scan",
            }
            reference = chgnet_references.get(reference_level)
            if reference is None:
                raise ValueError("reference_level_not_supported_by_selected_model")
        else:
            reference = defaults.get(
                str(model),
                {
                    "pbe": "mace/matpes-pbe",
                    "r2scan": "mace/matpes-r2scan",
                }.get(str(reference_level), "mace/mh-1"),
            )
        if model is None and arguments.get("purpose") in {"dynamics", "surface", "interface"}:
            reference = "pet-mad-m-v1.6.0"
        reason = "material_reference_level_and_purpose"
    if reference not in catalog["models"]:
        raise ValueError(f"local_weight_not_installed:{reference}")
    recipe = dict(catalog["models"][reference])
    if model and recipe["model_id"] != model:
        raise ValueError("local_model_and_weight_ref_conflict")
    if arguments.get("head") is not None:
        if arguments["head"] not in recipe.get("available_heads", []):
            raise ValueError("selected_head_not_in_local_checkpoint")
        recipe["head"] = arguments["head"]
    if recipe["model_id"] == "aimnet2":
        if kind == "material":
            raise ValueError("aimnet2_molecular_training_domain_required")
        if charge is None or multiplicity is None:
            raise ValueError("molecule_charge_and_multiplicity_required")
        metadata = recipe["metadata"]
        if metadata.get("supports_charged_systems") is False and charge != 0:
            raise ValueError("aimnet2_rxn_requires_neutral_system")
        if "aimnet2-pd" in reference and arguments.get("solvent_reference") != "cpcm_thf":
            raise ValueError("aimnet2_pd_requires_solvent_reference_cpcm_thf")
        if multiplicity != 1 and "aimnet2-nse" not in reference:
            raise ValueError("aimnet2_open_shell_requires_nse")
        if symbols:
            from ase.data import atomic_numbers

            if not {atomic_numbers[symbol] for symbol in symbols} <= set(
                metadata["implemented_species"]
            ):
                raise ValueError("local_model_elements_not_supported")
    if recipe["model_id"] in {"nequip", "allegro"}:
        metadata = recipe.get("metadata", {})
        mapping = arguments.get("species_to_type_name") or recipe.get("species_to_type_name")
        if mapping is None:
            mapping = metadata.get("species_to_type_name")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("local_nequip_species_mapping_required")
        if any(
            not isinstance(symbol, str) or not symbol
            or not isinstance(type_name, str) or not type_name
            for symbol, type_name in mapping.items()
        ):
            raise ValueError("local_nequip_species_mapping_invalid")
        if symbols and not set(symbols) <= set(mapping):
            raise ValueError("local_nequip_species_mapping_incomplete")
        recipe["species_to_type_name"] = dict(mapping)
        for field in ("energy_units_to_eV", "length_units_to_A"):
            value = arguments.get(field, recipe.get(field, metadata.get(field)))
            if (
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(f"local_nequip_{field}_invalid")
            if field == "length_units_to_A" and value != 1.0:
                raise ValueError("local_nequip_length_units_must_be_angstrom")
            recipe[field] = float(value)
    if kind == "molecule" and recipe["model_id"] in {"chgnet", "sevennet", "mattersim", "matgl"}:
        raise ValueError("material_model_not_selected_for_molecule")
    if kind == "material" and (recipe["variant"] in {"off", "omol", "polar", "orbmol"}):
        raise ValueError("selected_molecular_model_periodic_route_not_qualified")
    if kind == "material" and (
        charge not in (None, 0)
        or multiplicity is not None
        or any(external_field)
    ):
        raise ValueError("periodic_worker_cannot_condition_on_charge_spin_or_field")
    # The ASE adapter can store an info key even when the potential ignores
    # it. Of the registered molecular routes only PolarMACE consumes the field.
    if any(external_field) and (recipe["model_id"], recipe["variant"]) != ("mace", "polar"):
        raise ValueError("local_model_external_field_unsupported")
    if (
        kind == "molecule" and recipe["variant"] in {"mp", "pet_mad", "pet_oam", "orb_v3"}
        and (charge not in (None, 0) or multiplicity not in (None, 1))
    ):
        raise ValueError("local_model_molecular_charge_or_spin_unsupported")
    if magnetic_state not in (None, "unknown"):
        raise ValueError("local_worker_cannot_enforce_magnetic_state")
    species = recipe.get("metadata", {}).get("implemented_species")
    if symbols and species:
        from ase.data import atomic_numbers

        if not {atomic_numbers[s] for s in symbols} <= set(species):
            raise ValueError("local_model_elements_not_supported")
    reasons = []
    if not symbols or not species:
        reasons.append("checkpoint_element_support_unverified")
    if not recipe.get("metadata", {}).get("training_scope"):
        reasons.append("training_scope_unverified")
    if kind == "material":
        reasons.extend(["magnetic_state_uncontrolled", "periodic_charge_not_conditioned"])
        if arguments.get("purpose") in {"surface", "interface"} or arguments.get("adsorption"):
            reasons.append("surface_configurations_unvalidated")
    recipe["applicability"] = {
        "requested_elements": sorted(set(symbols or [])),
        "element_coverage": "supported" if symbols and species else "unverified",
        "boundary": kind,
        "training_scope": recipe.get("metadata", {}).get("training_scope"),
        "surface_adsorption": "unverified" if kind == "material" else "not_evaluated",
        "explicit_spin_control": "unsupported" if kind == "material" else "unverified",
        "charged_periodic_cell": "unsupported",
        "ood": "insufficient_evidence",
        "calibrated_accuracy": "insufficient_evidence",
        "screening_status": "observation_only",
        "decision_weight": None,
        "limitations": reasons,
    }
    if kind == "molecule" and (charge is None or multiplicity is None):
        raise ValueError("molecule_charge_and_multiplicity_required")
    if recipe["variant"] == "off" and (charge != 0 or multiplicity != 1):
        raise ValueError("mace_off_requires_neutral_closed_shell")
    device = arguments.get("device", "cpu")
    if device not in {"cpu", "mps", "cuda"}:
        raise ValueError("local_device_not_supported")
    mps_fallback = arguments.get("mps_fallback", False)
    if type(mps_fallback) is not bool:
        raise ValueError("local_mps_fallback_must_be_boolean")
    if mps_fallback and device != "mps":
        raise ValueError("local_mps_fallback_requires_mps_device")
    if "dtype" in arguments:
        fixed_sevennet = recipe["model_id"] == "sevennet" and arguments["dtype"] == recipe.get("dtype")
        if recipe["model_id"] not in {"mace", "orb", "upet"} and not fixed_sevennet:
            raise ValueError("local_model_dtype_override_not_supported")
        dtype = arguments["dtype"]
        if dtype not in {"float32", "float64"}:
            raise ValueError("local_model_dtype_not_supported")
        recipe["dtype"] = dtype
    if device == "mps" and recipe["model_id"] == "mace" and recipe["dtype"] != "float32":
        raise ValueError("local_mace_mps_requires_float32_calculator")
    recipe.update({
        "device": device,
        "mps_fallback": mps_fallback,
        "selection_reason": reason,
        "routing_version": ROUTING_VERSION,
    })
    return recipe


def check_recipe_paths(recipe: dict[str, Any]) -> None:
    path = Path(recipe["weights_path"])
    if not path.is_absolute() or not path.exists():
        raise ValueError("local_weights_path_unavailable")
    if recipe.get("model_id") == "aimnet2":
        # AIMNet 0.2.6 calculators/hf_hub.py opens the selected member and
        # config relative to model_argument, not the path hashed below.
        argument = Path(recipe["model_argument"])
        if path.suffix == ".safetensors" or argument.is_dir():
            member = recipe.get("ensemble_member", 0)
            if (
                type(member) is not int or member < 0 or not argument.is_absolute()
                or not argument.is_dir()
                or (argument / f"ensemble_{member}.safetensors").resolve() != path.resolve()
                or not recipe.get("config_path")
                or (argument / "config.json").resolve() != Path(recipe["config_path"]).resolve()
            ):
                raise ValueError("local_aimnet_member_mismatch")
        elif not argument.is_absolute() or argument.resolve() != path.resolve():
            raise ValueError("local_aimnet_member_mismatch")
    if recipe.get("config_path"):
        config = Path(recipe["config_path"])
        if not config.is_absolute() or not config.is_file():
            raise ValueError("local_model_config_unavailable")


def verify_recipe(recipe: dict[str, Any]) -> dict[str, str]:
    check_recipe_paths(recipe)
    digest = file_digest(Path(recipe["weights_path"]))
    if digest != recipe["weights_sha256"]:
        raise ValueError("local_weights_sha256_mismatch")
    identity = {"weights_sha256": digest}
    if recipe.get("config_path"):
        identity["config_sha256"] = file_digest(Path(recipe["config_path"]))
        if recipe.get("config_sha256") and identity["config_sha256"] != recipe["config_sha256"]:
            raise ValueError("local_model_config_sha256_mismatch")
    return identity


def configuration_from_handoff(path: Path) -> dict[str, Any]:
    """Generate machine configuration once; directory digests are not recomputed by discovery."""
    facts = json.loads(path.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = []
    for item in facts.get("other_preexisting_model_files", []):
        source = Path(item["path"])
        if "chgnet" in source.parts:
            family, environment = "chgnet", "main-py312"
            reference = "chgnet-" + source.parent.name
        elif source.name.startswith("mattersim-"):
            family, environment, reference = "mattersim", "main-py312", source.stem
        elif source.name == "checkpoint_sevennet_omni_i12.pth":
            family, environment, reference = "sevennet", "main-py312", "7net-omni-i12"
        elif source.name == "model.json" and "matgl" in source.parts:
            family, environment, reference = "matgl", "compat-py312", "m3gnet-mp-2021.2.8-pes"
            source = source.parent
        else:
            continue
        models.append(
            {
                "weight_ref": reference,
                "model_id": family,
                "variant": "generic",
                "weights_path": str(source),
                "weights_sha256": file_digest(source),
                "python_environment": environment,
                "dtype": "float32",
                "model_modal": "mpa" if family == "sevennet" else None,
                "chgnet_model_version": reference.removeprefix("chgnet-")
                if family == "chgnet"
                else None,
                "available_heads": [],
            }
        )
    config_digests = {}
    for item in facts["models"]:
        if item.get("config_path"):
            tested = json.loads(Path(item["installation_test"]["result_path"]).read_text())
            config_digests[item["id"]] = tested["config_sha256"]
    return {
        "schema_version": "chem.local-models.v1",
        "handoff_path": str(path.resolve()),
        "models": models,
        "config_sha256": config_digests,
    }
