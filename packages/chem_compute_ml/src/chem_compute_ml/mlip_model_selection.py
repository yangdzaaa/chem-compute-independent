"""Select only existing model families and weights without loading a model or downloading files."""

from __future__ import annotations

import os

from chem_compute_core.runtime_support import JsonDict, optional_string

REMOTE_RUNTIME_ROOT = os.environ.get("CHEM_MLIP_RUNTIME_ROOT", "").strip()


EVIDENCE_BOUNDARY = (
    "MLIP prescreen/developer-tool evidence only; never final DFT, product artifact "
    "promotion, accepted scientific result, or claim-release evidence."
)


MODEL_DEFAULTS = {
    "chgnet": "chgnet-r2scan",
    "sevennet": "7net-omni-i12",
    "mattersim": "mattersim-v1.0.0-5M",
    # Keep unverified additions blocked until the new runtime is probed.
    "mace": "mace-mp-0",
    "matgl": "m3gnet-mp-2021.2.8-pes",
}


WEIGHTS: dict[str, dict[str, JsonDict]] = {
    "chgnet": {
        "chgnet-0.2.0": {
            "status": "ready",
            "loader_ref": "0.2.0",
            "source": "CHGNet package pretrained registry",
            "notes": "Earlier MPtrj-pretrained CHGNet checkpoint.",
        },
        "chgnet-0.3.0": {
            "status": "ready",
            "loader_ref": "0.3.0",
            "source": "CHGNet package pretrained registry",
            "notes": "Default MPtrj-pretrained CHGNet checkpoint in CHGNet 0.4.2.",
        },
        "chgnet-r2scan": {
            "status": "ready",
            "loader_ref": "r2scan",
            "source": "CHGNet package pretrained registry",
            "notes": "R2SCAN transfer-learning checkpoint; default CHGNet selection.",
        },
    },
    "sevennet": {
        "7net-0": {
            "status": "ready",
            "path": f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-0/checkpoint_sevennet_0.pth",
            "source": "SevenNet public pretrained registry",
        },
        "7net-0_22may2024": {
            "status": "ready",
            "path": (
                f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-0_22may2024/checkpoint_sevennet_0.pth"
            ),
            "source": "SevenNet public pretrained registry",
        },
        "7net-l3i5": {
            "status": "ready",
            "path": f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-l3i5/checkpoint_l3i5.pth",
            "source": "SevenNet public pretrained registry",
        },
        "7net-mf-0": {
            "status": "ready",
            "path": f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-mf-0/checkpoint_sevennet_mf_0.pth",
            "source": "SevenNet public pretrained registry",
        },
        "7net-mf-ompa": {
            "status": "ready",
            "path": (
                f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-mf-ompa/"
                "checkpoint_sevennet_mf_ompa.pth"
            ),
            "source": "SevenNet public pretrained registry",
        },
        "7net-omat": {
            "status": "ready",
            "path": f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-omat/checkpoint_sevennet_omat.pth",
            "source": "SevenNet public pretrained registry",
        },
        "7net-omni": {
            "status": "ready",
            "path": f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-omni/checkpoint_sevennet_omni.pth",
            "modal_default": "omat24",
            "source": "SevenNet public pretrained registry",
        },
        "7net-omni-i8": {
            "status": "ready",
            "path": (
                f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-omni-i8/"
                "checkpoint_sevennet_omni_i8.pth"
            ),
            "modal_default": "mpa",
            "source": "SevenNet public pretrained registry",
        },
        "7net-omni-i12": {
            "status": "ready",
            "path": (
                f"{REMOTE_RUNTIME_ROOT}/models/sevennet/7net-omni-i12/"
                "checkpoint_sevennet_omni_i12.pth"
            ),
            "modal_default": "mpa",
            "source": "SevenNet public pretrained registry",
            "notes": "Largest installed public SevenNet-Omni checkpoint.",
        },
    },
    "mattersim": {
        "mattersim-v1.0.0-1M": {
            "status": "ready",
            "path": (
                f"{REMOTE_RUNTIME_ROOT}/models/mattersim/mattersim-v1.0.0-1M/"
                "mattersim-v1.0.0-1M.pth"
            ),
            "source": "MatterSim public checkpoint registry",
            "notes": "Lightweight public checkpoint.",
        },
        "mattersim-v1.0.0-5M": {
            "status": "ready",
            "path": (
                f"{REMOTE_RUNTIME_ROOT}/models/mattersim/mattersim-v1.0.0-5M/"
                "mattersim-v1.0.0-5M.pth"
            ),
            "source": "MatterSim public checkpoint registry",
            "notes": "Largest public MatterSim runtime checkpoint currently installed.",
        },
        "mattersim-v1.0.0-35M": {
            "status": "not_public_or_not_supported",
            "source": "MatterSim paper/training-scale reference",
            "notes": "Do not schedule; this is not an installed public runtime checkpoint.",
        },
    },
    "mace": {
        "mace-mp-0": {
            "status": "ready",
            "loader_ref": "MACE-MP-0",
            "package_version": "mace-torch==0.3.16",
            "path": (f"{REMOTE_RUNTIME_ROOT}/models/mace/mace-mp-0/mace-mpa-0-medium.model"),
            "sha256": "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638",
            "source": "MACE official foundation-model registry",
            "notes": "Package, checkpoint load, and CPU single-structure smoke verified on yzw-cluster.",
        },
    },
    "matgl": {
        "m3gnet-mp-2021.2.8-pes": {
            "status": "ready",
            "loader_ref": "M3GNet-MP-2021.2.8-PES",
            "package_version": "matgl==1.0.0; dgl==2.4.0",
            "path": f"{REMOTE_RUNTIME_ROOT}/models/matgl/m3gnet-mp-2021.2.8-pes",
            "files_sha256": {
                "model.pt": "d4922ab730f066764d461886903756533841264a4ea633fc2e7d47b0eede4e21",
                "state.pt": "a9aa723705bd1a242ec8749332f137811c4a94e17995a564f8f94a9aca68061b",
                "model.json": "0408617094914af6ad42419ec5a5a61c1940a9326191a660989871c824c857f0",
            },
            "runtime_env": {"LD_LIBRARY_PATH": "/opt/pub/toolkits/anaconda3/lib"},
            "source": "MatGL official pretrained model registry",
            "notes": "Package, DGL loader, checkpoint load, and CPU single-structure smoke verified on yzw-cluster.",
        },
    },
}


def mlip_select_model_weight(arguments: JsonDict) -> JsonDict:
    if arguments.get("execution_site") == "local":
        from chem_compute_ml.local_catalog import select_local_model

        try:
            elements = arguments.get("elements")
            if elements is not None:
                from ase.data import atomic_numbers

                if not isinstance(elements, list) or not elements or any(
                    not isinstance(s, str) or not atomic_numbers.get(s) for s in elements
                ):
                    raise ValueError("invalid_element_symbols")
            if arguments.get("system_kind") not in (None, "material", "molecule"):
                raise ValueError("invalid_system_kind")
            charge, multiplicity = arguments.get("charge"), arguments.get("multiplicity")
            if charge is not None and type(charge) is not int:
                raise ValueError("charge_must_be_integer")
            if multiplicity is not None and (type(multiplicity) is not int or multiplicity < 1):
                raise ValueError("multiplicity_must_be_positive_integer")
            if not arguments.get("system_kind") and (
                charge is not None or multiplicity is not None
                or any(arguments.get("external_field", ())) or elements is not None
            ):
                raise ValueError("local_state_requires_system_kind")
            if arguments.get("special_electronic_state") is not None:
                raise ValueError("local_worker_cannot_enforce_special_electronic_state")
            recipe = select_local_model(arguments, symbols=elements)
            capabilities = selection_capabilities(recipe)
        except (ValueError, KeyError, OSError, TypeError, OverflowError) as exc:
            blocked = dict(status="blocked", execution_site="local", blockers=[str(exc)],
                           can_promote_to_success=False)
            if (str(exc) == "local_worker_cannot_enforce_magnetic_state"
                    and arguments.get("system_kind") == "material" and elements
                    and arguments.get("magnetic_state") in ("ferromagnetic", "antiferromagnetic")):
                # The adapter rejects spin before checking checkpoint species. Audit
                # composition only, never return this unconstrained recipe for scoring.
                try:
                    scope = select_local_model(dict(arguments, magnetic_state="unknown"), symbols=elements)
                    cap = selection_capabilities(scope)
                except (ValueError, KeyError, OSError, TypeError, OverflowError) as other:
                    blocked["blockers"].append(str(other))
                    return blocked
                blocked["state_capabilities"] = cap
                if cap["element_coverage"] == "supported" and cap["magnetic_state_control"] == "unsupported":
                    blocked["dft_preview"] = dict(
                        server="vasp", tool="vasp_recommend_task_settings",
                        arguments=dict(task_family="static", magnetic_order=dict(mode="wyckoff")),
                        required=["workdir"], elements=elements, magnetic_state=arguments["magnetic_state"],
                        requested_reference_level=arguments.get("reference_level"),
                        review="Use the matching POSCAR. Review site groups, then supply group_moments "
                               "in mu_B for collinear seed previews. Keep geometry and DFT settings fixed. "
                               "Verify converged site projections, not just cell totals or small energy gaps.",
                    )
            return blocked
        return dict(
            status="ok", execution_site="local", model=recipe["model_id"],
            weight_ref=recipe["weight_ref"], recipe=recipe,
            state_capabilities=capabilities, can_promote_to_success=False,
        )
    if (
        arguments.get("charge") is not None or arguments.get("multiplicity") is not None
        or arguments.get("magnetic_state") not in (None, "unknown")
        or arguments.get("special_electronic_state") is not None or "elements" in arguments
        or any(arguments.get("external_field", ()))
    ):
        return dict(status="blocked", blockers=["remote_model_state_or_elements_not_verified"],
                    can_promote_to_success=False)
    model = optional_string(arguments.get("model"))
    weight_ref = optional_string(arguments.get("weight_ref"))
    task = (optional_string(arguments.get("task")) or "").lower()
    preference = optional_string(arguments.get("preference")) or "best"
    model = _normalize_model(model) if model else _select_model_from_task(task, preference)
    if not weight_ref:
        weight_ref = _select_weight(model, task, preference)
    return _selection_payload(model, weight_ref, task, preference)


def selection_capabilities(recipe: JsonDict) -> JsonDict:
    """Describe the selected adapter and checkpoint, never infer state support from elements."""
    scope = recipe["applicability"]
    material = scope["boundary"] == "material"
    # local_worker supplies charge and mult explicitly to AIMNet2ASE. Other
    # adapters can store ASE info without the checkpoint consuming those keys.
    aimnet = recipe["model_id"] == "aimnet2"
    neutral_only = material or recipe["variant"] in {"off", "mp", "pet_mad", "pet_oam", "orb_v3"}
    charge = mult = "unsupported" if neutral_only else "unverified"
    if aimnet:
        charged = recipe["metadata"].get("supports_charged_systems")
        if type(charged) is bool:
            charge = "supported" if charged else "unsupported"
        mult = "unsupported"
        if "aimnet2-nse" in recipe["weight_ref"]:
            family = recipe["metadata"].get("family_name")
            mult = "supported" if family == "aimnet2-nse" else "unverified"
    # Mirror select_local_model: only the molecular PolarMACE adapter
    # consumes the external field, even though ASE can store it for others.
    field = scope["boundary"] == "molecule" and (recipe["model_id"], recipe["variant"]) == ("mace", "polar")
    return dict(
        external_field="supported" if field else "unsupported",
        model_id=recipe["model_id"], weight_ref=recipe["weight_ref"], weights_sha256=recipe.get("weights_sha256"),
        head=recipe.get("head"), boundary=scope["boundary"], element_coverage=scope["element_coverage"],
        training_scope=scope.get("training_scope"), surface_adsorption=scope["surface_adsorption"],
        magnetic_state_control="unsupported", nonzero_charge=charge,
        adapter_state_inputs="explicit_charge_and_multiplicity" if aimnet else "see_recipe",
        open_shell_multiplicity=mult, special_electronic_state="unsupported",
        accuracy="unverified", decision_weight=None,
    )


def _normalize_model(model: str) -> str:
    key = model.strip().lower().replace("_", "-")
    aliases = {
        "chg": "chgnet",
        "sevenn": "sevennet",
        "seven-net": "sevennet",
        "matter-sim": "mattersim",
        "mace-mp": "mace",
        "m3gnet": "matgl",
        "mat-gl": "matgl",
    }
    return aliases.get(key, key)


def _select_model_from_task(task: str, preference: str) -> str:
    if "mace" in task:
        return "mace"
    if "m3gnet" in task or "matgl" in task:
        return "matgl"
    if "r2scan" in task or "chg" in task or "charge" in task:
        return "chgnet"
    if "fast" in task or "light" in task or preference == "fast":
        return "mattersim"
    if "cross" in task or "agreement" in task or preference == "cross_model":
        return "sevennet"
    if "omni" in task or "many element" in task or "universal" in task:
        return "sevennet"
    return "sevennet"


def _select_weight(model: str, task: str, preference: str) -> str:
    if model == "mattersim" and preference == "fast":
        return "mattersim-v1.0.0-1M"
    if model == "sevennet" and preference == "compatibility":
        return "7net-omni"
    if model == "chgnet" and preference == "compatibility":
        return "chgnet-0.3.0"
    return MODEL_DEFAULTS[model]


def _selection_payload(model: str, weight_ref: str, task: str, preference: str) -> JsonDict:
    if model not in WEIGHTS:
        return {
            "status": "failed",
            "failure_class": "unknown_model",
            "model": model,
            "available_models": sorted(WEIGHTS),
            "can_promote_to_success": False,
        }
    record = WEIGHTS[model].get(weight_ref)
    if record is None:
        return {
            "status": "failed",
            "failure_class": "unknown_weight_ref",
            "model": model,
            "weight_ref": weight_ref,
            "available_weight_refs": sorted(WEIGHTS[model]),
            "can_promote_to_success": False,
        }
    if record["status"] not in {"ready"}:
        return {
            "status": "blocked",
            "failure_class": "weight_not_ready",
            "model": model,
            "weight_ref": weight_ref,
            "weight_status": record["status"],
            "weight_record": record,
            "can_promote_to_success": False,
        }
    return {
        "status": "ok",
        "model": model,
        "weight_ref": weight_ref,
        "task": task or None,
        "preference": preference,
        "weight_record": record,
        "evidence_boundary": EVIDENCE_BOUNDARY,
        "can_promote_to_success": False,
    }
