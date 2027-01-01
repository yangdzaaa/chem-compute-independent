"""Local scoring and bounded relaxation through the existing MLIP tool contracts."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, cast

from chem_compute_core.file_output import publish_new_bytes
from chem_compute_core.local_process import local_science_environment, run_local_process

from chem_compute_ml.force_conventions import raw_prediction
from chem_compute_ml.json_records import parse_json_record
from chem_compute_ml.local_catalog import read_catalog, select_local_model, verify_recipe
from chem_compute_ml.local_worker import (
    artifact_stats,
    evaluated_thread_counts,
    finite_json_number,
    optimizer_constraints,
    ordered_geometry,
    read_ase_frames,
)

LOCAL_FIELDS = {
    "execution_site": {"type": "string", "enum": ["local", "remote"]},
    "device": {
        "type": "string", "enum": ["cpu", "mps", "cuda"],
        "description": "Local inference device. Defaults to cpu; unavailable devices fail without fallback.",
    },
    "mps_fallback": {
        "type": "boolean",
        "description": "Explicitly allow PyTorch to run MPS-unsupported operators on CPU. Defaults to false and is only valid with device=mps.",
    },
    "dtype": {
        "type": "string", "enum": ["float32", "float64"],
        "description": "Optional precision override for MACE, Orb or UPET. MACE on MPS requires explicit float32. SevenNet accepts only the registered precision.",
    },
    "system_kind": {"type": "string", "enum": ["molecule", "material"]},
    "purpose": {
        "type": "string",
        "enum": ["screen", "reaction", "dynamics", "surface", "interface"],
    },
    "reference_level": {"type": "string", "enum": ["pbe", "r2scan", "b97-3c"]},
    "solvent_reference": {"type": "string", "enum": ["vacuum", "cpcm_thf"]},
    "charge": {"type": "integer"},
    "multiplicity": {"type": "integer", "minimum": 1},
    "magnetic_state": {
        "type": "string",
        "enum": ["unknown", "nonmagnetic", "ferromagnetic", "antiferromagnetic"],
        "description": "Requested periodic electronic state. Only unknown is accepted by local workers.",
    },
    "head": {"type": "string"},
    "external_field": {
        "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
        "description": "Local molecular field in the registered PolarMACE convention. Other routes require zero.",
    },
    "species_to_type_name": {
        "type": "object",
        "additionalProperties": {"type": "string", "minLength": 1},
        "description": "Required for deployed NequIP/Allegro models. Maps each chemical symbol to the deployed type name.",
    },
    "energy_units_to_eV": {
        "type": "number", "exclusiveMinimum": 0,
        "description": "NequIP/Allegro deployed-model output conversion to eV.",
    },
    "length_units_to_A": {
        "type": "number", "const": 1.0,
        "description": "NequIP/Allegro ASE adapter requires the deployed coordinate length unit to be angstrom.",
    },
    "record_stress": {
        "type": "boolean",
        "description": "Return native ASE Voigt stress in tensile-positive eV/angstrom^3 when the selected model provides it.",
    },
    "all_frames": {"type": "boolean"},
}


def local_profile(live_probe: bool = False) -> dict[str, Any]:
    try:
        catalog = read_catalog()
        for recipe in catalog["models"].values():
            recipe["weights_present"] = Path(recipe["weights_path"]).exists()
            python = Path(recipe["python"])
            recipe["python_present"] = python.is_absolute() and python.is_file()
            recipe["verification"] = "not_evaluated"
            if live_probe:
                try:
                    verify_recipe(recipe)
                    recipe["verification"] = "hash_verified"
                except (ValueError, OSError) as exc:
                    recipe["verification"] = str(exc)
        return {
            "status": "ok",
            "execution_site": "local",
            **catalog,
            "defaults": {"device": "cpu", "threads": 2, "blas_threads": 1},
            "loaded_models": False,
            "publication_ready": False,
        }
    except (ValueError, KeyError, OSError) as exc:
        return {"status": "needs_configuration", "execution_site": "local", "error": str(exc)}


def local_select(arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        recipe = select_local_model(arguments)
        return {
            "status": "ok",
            "execution_site": "local",
            "model": recipe["model_id"],
            "weight_ref": recipe["weight_ref"],
            "recipe": recipe,
            "can_promote_to_success": False,
        }
    except (ValueError, KeyError, OSError) as exc:
        return {"status": "blocked", "blockers": [str(exc)], "execution_site": "local"}


def local_inference(arguments: dict[str, Any], *, relax: bool = False) -> dict[str, Any]:
    """Keep inference in the model environment; only ASE structure IO is used here."""
    execution = {"process_started": False, "execution_performed": False}
    try:
        return _local_inference(arguments, relax=relax, execution=execution)
    except (
        ValueError,
        OverflowError,
        ImportError,
        KeyError,
        OSError,
        TypeError,
        IndexError,
        ZeroDivisionError,
        subprocess.TimeoutExpired,
    ) as exc:
        return {
            **execution,
            "status": "failed",
            "failure_class": type(exc).__name__,
            "blockers": [str(exc)],
            "execution_site": "local",
            "publication_ready": False,
            **(
                {
                    "process_started": True,
                    "execution_performed": True,
                    "source_mode": "real.local",
                    "execution_completed": False,
                }
                if isinstance(exc, subprocess.TimeoutExpired)
                else {}
            ),
        }


def local_score_many(arguments: dict[str, Any]) -> dict[str, Any]:
    """Run each exact checkpoint in its own local worker, in the requested order."""
    from chem_compute_ml.mlip_comparison import _invalid_ranking_option, joint_score_agreement

    refs = arguments["weight_refs"]
    summary = arguments.get("result_view") == "summary"
    if summary:
        arguments = dict(arguments, compact=True)
    if arguments.get("atomic_archive") and not arguments.get("compact"):
        return {"status": "blocked", "blockers": ["atomic_archive_requires_compact"]}
    if (
        not isinstance(refs, list)
        or len(refs) < 2
        or not all(isinstance(ref, str) and ref.strip() for ref in refs)
        or len(set(refs)) != len(refs)
        or {"model", "weight_ref", "model_id"} & arguments.keys()
    ):
        return {"status": "blocked", "blockers": ["specify_only_distinct_local_weight_refs"]}
    if issue := _invalid_ranking_option(arguments):
        return {"status": "blocked", "blockers": [issue]}
    preview = arguments.get("dry_run", True)
    budget = arguments.get("max_new_frames_total")
    workers = arguments.get("model_workers", 1)
    if type(workers) is not int or not 1 <= workers <= 2:
        return {"status": "blocked", "blockers": ["invalid_local_model_workers"]}
    if workers > 1 and (budget is not None or type(arguments.get("threads")) is not int):
        return {"status": "blocked", "blockers": ["parallel_models_require_threads_and_no_total_frame_budget"]}
    if budget is not None and (
        type(budget) is not int or not 0 <= budget <= 128 * len(refs)
        or not arguments.get("checkpoint")
    ):
        return {"status": "blocked", "blockers": ["joint_frame_budget_requires_checkpoint"]}
    pins = arguments.get("expected_weight_sha256", {})
    if not isinstance(pins, dict) or (
        "expected_weight_sha256" in arguments and pins.keys() != set(refs)
    ):
        return {"status": "blocked", "blockers": ["weight_fingerprints_must_match_weight_refs"]}
    per_model_limit = arguments.get("max_new_frames", 128)
    if type(per_model_limit) is not int or not 0 <= per_model_limit <= 128:
        return {"status": "blocked", "blockers": ["invalid_per_model_frame_budget"]}
    expected = "preview" if preview else "ok"
    options = {
        k: v
        for k, v in arguments.items()
        if k
        not in {
            "weight_refs",
            "max_new_frames_total",
            "expected_weight_sha256",
            "atomic_archive",
            "compact",
            "force_floor_eV_A",
            "top_k",
            "tie_tolerance_ev",
            "result_view",
            "model_workers",
        }
    }
    # Stage one read of the input window for the whole exact-weight panel.
    source_snapshot = {"lock": Lock(), "explicit_top_k": arguments.get("top_k")}

    def score(ref, allowance=None):
        request = {**options, "weight_ref": ref, "_source_snapshot": source_snapshot}
        if pins:
            request["expected_weight_sha256"] = pins[ref]
        if allowance is not None:
            request["max_new_frames"] = allowance
        try:
            item = local_inference(request)
        except Exception as exc:
            # Preserve prior scores if a model-specific adapter fails outside normal worker errors.
            item = {"status": "failed", "failure_class": type(exc).__name__, "blockers": [str(exc)]}
        return {**item, "weight_ref": ref}

    remaining = budget
    charged_frames = 0
    if workers > 1 and not preview:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as executor:
            models = list(executor.map(score, refs))
    else:
        models = []
        for index, ref in enumerate(refs):
            allowance = None
            if remaining is not None:
                weights_remaining = len(refs) - index
                allowance = min(per_model_limit, (remaining + weights_remaining - 1) // weights_remaining)
            item = score(ref, allowance)
            if allowance is not None:
                # Reserve the allowance on interruption or uncertain launch. A rejected
                # weight cannot consume frames before its process has started.
                unstarted = item.get("process_started") is False or item["status"] == "preview"
                count = item.get("new_frames", 0 if unstarted else allowance)
                charged_frames += count
                remaining -= count
                item.update(frame_allowance=allowance, budget_charged_frames=count)
            models.append(item)
    agreement = joint_score_agreement(models, arguments)
    if arguments.get("compact"):
        for model in models:
            if model["status"] == "ok":
                try:
                    _compact_records(
                        model, Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]).expanduser().resolve(),
                        atomic_archive=arguments.get("atomic_archive", False),
                        summary=summary,
                    )
                except (OSError, ValueError) as exc:
                    # Preserve parsed scores if saving the optional detail file failed.
                    model["compact_error"] = str(exc)
    if summary and any(m["status"] == "ok" for m in models):
        try:
            agreement = _compact_agreement(agreement, evidence=Path(
                os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]
            ).expanduser().resolve())
        except (OSError, ValueError) as exc:
            agreement = {**agreement, "compact_error": str(exc)}
    pending = [m["weight_ref"] for m in models if m["status"] == "partial"]
    failures = [m["weight_ref"] for m in models if m["status"] not in (expected, "partial")]
    started = any(m.get("process_started") for m in models)
    complete = not failures and not pending and not preview
    partial = (
        failures
        or pending
        or any("compact_error" in m for m in models)
        or "compact_error" in agreement
        or (complete and agreement["status"] != "ok")
    )
    inputs = {m["input_sha256"] for m in models if m.get("input_sha256")}
    outputs = [[m["weight_ref"], m["output_hash"]] for m in models if m.get("output_hash")]
    return {
        "status": "failed" if len(failures) == len(refs) else "partial" if partial else expected,
        "execution_site": "local",
        "backend": "local",
        "source_mode": "real.local" if started else "preview" if preview else "unknown",
        "execution_requested": not preview,
        "process_started": started,
        "execution_performed": any(m.get("execution_performed") for m in models),
        "execution_completed": complete,
        "output_collected": complete,
        "output_parsed": complete,
        "integrity_passed": complete and agreement["status"] == "ok",
        "input_hash": next(iter(inputs)) if len(inputs) == 1 else None,
        "output_hash": hashlib.sha256(json.dumps(outputs).encode()).hexdigest()
        if outputs
        else None,
        "output_hash_basis": "sha256 of ordered JSON pairs [weight_ref, worker_stdout_sha256]",
        "files_written": any(m.get("files_written") for m in models),
        "models": models,
        "model_workers": workers if started else 0,
        "failed_weight_refs": failures,
        "pending_weight_refs": pending,
        "agreement": agreement,
        **(
            {"frame_budget": dict(limit=budget, charged=charged_frames, remaining=remaining)}
            if budget is not None else {}
        ),
        "publication_ready": False,
        "can_promote_to_success": False,
    }


@lru_cache(maxsize=4)
def _extxyz_offsets(path: Path, source_hash: str) -> tuple[int, ...]:
    """Index standard ExtXYZ records, binding offsets to the same bytes as the receipt."""
    digest = hashlib.sha256()
    offsets = [0]
    with path.open("rb") as stream:
        while header := stream.readline():
            try:
                atoms = int(header)
            except ValueError:
                # ASE handles variants such as VEC records and trailing whitespace.
                return ()
            if not 1 <= atoms <= 512 or len(offsets) > 65_536:
                return ()
            digest.update(header)
            for _ in range(atoms + 1):
                line = stream.readline()
                if not line:
                    return ()
                digest.update(line)
            offsets.append(stream.tell())
    if digest.hexdigest() != source_hash:
        raise ValueError("local_inference_inputs_changed")
    return tuple(offsets)


def _read_frames(source, index, source_hash):
    from ase.io import read
    from ase.io.formats import UnknownFileTypeError

    if isinstance(index, slice) and source.suffix.lower() == ".extxyz":
        offsets = _extxyz_offsets(source, source_hash)
        if offsets:
            start = min(index.start, len(offsets) - 1)
            stop = min(index.stop, len(offsets) - 1)
            if start == stop:
                return []
            size = offsets[stop] - offsets[start]
            if size <= 32 * 1024**2:
                with source.open("rb") as stream:
                    stream.seek(offsets[start])
                    content = stream.read(size)
                if len(content) != size:
                    raise ValueError("local_inference_inputs_changed")
                return read(io.StringIO(content.decode()), index=":", format="extxyz")
    # The verified path is literal. ASE otherwise interprets a suffix such as
    # @0 as an index into a different file without the suffix.
    try:
        return read_ase_frames(source, index)
    except UnknownFileTypeError as exc:
        raise ValueError("unsupported_local_structure_format") from exc


def _check_frame_state(frames, arguments):
    """Validate electronic metadata forwarded to the calculator through ASE Atoms.info."""
    import numpy as np

    fields = {
        "charge": arguments.get("charge"),
        "spin": arguments.get("multiplicity"),
        "mult": arguments.get("multiplicity"),
        "spin_multiplicity": arguments.get("multiplicity"),
        "external_field": arguments.get("external_field"),
    }
    for frame in frames:
        for field, declared in fields.items():
            if field not in frame.info:
                continue
            observed = frame.info[field]
            try:
                value = np.asarray(observed, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid_structure_electronic_state:{field}") from exc
            shape = (3,) if field == "external_field" else ()
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid_structure_electronic_state:{field}")
            if declared is not None and not np.array_equal(value, declared):
                raise ValueError(f"structure_electronic_state_conflict:{field}")
            if declared is None and (field in {"spin", "mult", "spin_multiplicity"} or value.any()):
                raise ValueError(f"declare_structure_electronic_state_explicitly:{field}")


def _source_stat(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _source_window(source, index, arguments, snapshot):
    with snapshot["lock"] if snapshot is not None else nullcontext():
        stat = _source_stat(source)
        if snapshot is not None and "frames" in snapshot:
            if snapshot["stat"] != stat:
                raise ValueError("local_inference_inputs_changed")
            return snapshot["sha256"], [frame.copy() for frame in snapshot["frames"]]
        with source.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if arguments.get("expected_input_sha256", sha) != sha:
            raise ValueError("local_structure_fingerprint_mismatch")
        frames = _read_frames(source, index, sha)
        if _source_stat(source) != stat:
            raise ValueError("local_inference_inputs_changed")
        if not isinstance(frames, list):
            frames = [frames]
        if snapshot is not None and 1 <= len(frames) <= 128:
            snapshot.update(sha256=sha, stat=stat, frames=[frame.copy() for frame in frames])
        return sha, frames


def _verify_source_after_worker(source, expected, snapshot):
    with snapshot["lock"] if snapshot is not None else nullcontext():
        stamp = _source_stat(source)
        if snapshot is not None and stamp != snapshot["stat"]:
            raise ValueError("local_inference_inputs_changed")
        with source.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected or _source_stat(source) != stamp:
            raise ValueError("local_inference_inputs_changed")


def _local_inference(
    arguments: dict[str, Any], *, relax: bool, execution: dict[str, bool],
) -> dict[str, Any]:
    import numpy as np
    from ase.constraints import FixAtoms, FixCartesian, FixedLine, FixedPlane, FixScaled
    from ase.io import read, write
    from ase.io.jsonio import encode

    summary = arguments.get("result_view") == "summary"
    if summary:
        arguments = dict(arguments, compact=True)
    if arguments.get("atomic_archive") and not arguments.get("compact"):
        raise ValueError("atomic_archive_requires_compact")
    source = Path(arguments["structure"]).expanduser()
    project = arguments.get("project_root")
    if project:
        source = Path(project).expanduser() / source
    source = source.resolve(strict=True)
    root = Path(project or source.parent).expanduser().resolve(strict=True)
    if not source.is_relative_to(root):
        raise ValueError("local_structure_outside_project")
    frame_range = arguments.get("frame_range")
    frame_offset = 0
    # Inspect one frame past the supported limit so oversized inputs fail with bounded parsing.
    frame_index = slice(0, 129) if arguments.get("all_frames") else -1
    if frame_range is not None:
        frame_offset, count = frame_range["offset"], frame_range["limit"]
        if (
            relax or arguments.get("height_scan") or arguments.get("all_frames")
            or type(frame_offset) is not int or frame_offset < 0
            or type(count) is not int or not 1 <= count <= 128
        ):
            raise ValueError("invalid_local_score_frame_range")
        frame_index = slice(frame_offset, frame_offset + count)
    snapshot = arguments.get("_source_snapshot")
    source_hash, frames = _source_window(source, frame_index, arguments, snapshot)
    policy = arguments.get("adsorption")
    scan = arguments.get("height_scan")
    limit = arguments.get("max_new_frames")
    if limit is not None and (
        relax or not arguments.get("checkpoint") or type(limit) is not int or not 0 <= limit <= 128
    ):
        raise ValueError("max_new_frames_requires_checkpointed_score")
    if not 1 <= len(frames) <= 128 or any(not 1 <= len(atoms) <= 512 for atoms in frames):
        raise ValueError("local_inference_requires_1_to_128_frames_of_1_to_512_atoms")
    if any(not np.isfinite(a.positions).all() or not np.isfinite(a.cell.array).all() for a in frames):
        raise ValueError("local_structure_nonfinite_geometry")
    scan_origin = frames[0].copy() if scan else None
    if scan is not None:
        from chem_compute_ml.adsorption_scan import scan_positions

        if not policy or relax or arguments.get("all_frames"):
            raise ValueError("scan_requires_adsorption_and_one_source_geometry")
        positions = scan_positions(frames[0], policy, scan)
        frames = [frames[0].copy() for _ in positions]
        for atoms, pos in zip(frames, positions, strict=True):
            atoms.positions[:] = pos
    # Check the actual window (or expanded scan) before loading any weight.
    # Omitted top_k retains the historical up-to-five recommendation.
    if snapshot is not None and (snapshot.get("explicit_top_k") or 0) > len(frames):
        raise ValueError("top_k_exceeds_selected_frame_count")
    symbols, pbc = cast(Any, frames[0].get_chemical_symbols)(), frames[0].pbc.tolist()
    candidate_groups = arguments.get("candidate_groups")

    def constraints(atoms):
        return json.dumps(
            [c.todict() for c in atoms.constraints], sort_keys=True, default=lambda x: x.tolist()
        )

    if candidate_groups is not None and (
        relax or policy is not None or not isinstance(candidate_groups, list)
        or len(candidate_groups) != len(frames)
        or any(not isinstance(group, str) or not group.strip() for group in candidate_groups)
    ):
        raise ValueError("invalid_local_candidate_groups")
    if candidate_groups is None and any(constraints(a) != constraints(frames[0]) for a in frames):
        raise ValueError("local_candidates_require_same_constraints")
    if policy is not None:
        from chem_compute_ml.adsorption import describe, equivalence, force_metrics, trajectory

        describe(frames[0], policy)
    env = local_science_environment(arguments.get("threads"))
    if candidate_groups is None and any(
        cast(Any, atoms.get_chemical_symbols)() != symbols or atoms.pbc.tolist() != pbc
        for atoms in frames
    ):
        raise ValueError("local_candidates_require_same_composition_and_boundary")
    charge, multiplicity = arguments.get("charge"), arguments.get("multiplicity")
    if charge is not None and type(charge) is not int:
        raise ValueError("charge_must_be_integer")
    if multiplicity is not None and (type(multiplicity) is not int or multiplicity < 1):
        raise ValueError("multiplicity_must_be_positive_integer")
    _check_frame_state(frames, arguments)
    if not any(pbc) and charge is not None and multiplicity is not None:
        electrons = int(frames[0].numbers.sum()) - charge
        if electrons < multiplicity - 1 or (electrons - multiplicity + 1) % 2:
            raise ValueError("charge_multiplicity_electron_parity_mismatch")
    if candidate_groups is not None:
        if snapshot is None:
            catalog = read_catalog()
        else:
            with snapshot["lock"]:
                if "catalog" not in snapshot:
                    snapshot["catalog"] = read_catalog()
                catalog = snapshot["catalog"]
    else:
        catalog = None
    recipe = select_local_model(arguments, symbols=symbols, pbc=pbc, catalog=catalog)
    if recipe["device"] == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1" if recipe["mps_fallback"] else "0"
    group_applicability = {}
    if candidate_groups is not None:
        compositions = {}
        for group, frame in zip(candidate_groups, frames, strict=True):
            elements = frame.get_chemical_symbols()
            # Index-based constraints must apply to the same ordered species within a group.
            composition = (
                elements if frame.constraints else sorted(elements),
                frame.pbc.tolist(),
                constraints(frame),
            )
            if compositions.setdefault(group, composition) != composition:
                raise ValueError("candidate_group_composition_boundary_or_constraints_mismatch")
        worker_recipe = {k: v for k, v in recipe.items() if k != "applicability"}
        for group, (elements, boundary, _) in compositions.items():
            if not any(boundary) and charge is not None and multiplicity is not None:
                from ase.data import atomic_numbers

                electrons = sum(atomic_numbers[element] for element in elements) - charge
                if electrons < multiplicity - 1 or (electrons - multiplicity + 1) % 2:
                    raise ValueError("charge_multiplicity_electron_parity_mismatch")
            selection = select_local_model(arguments, symbols=elements, pbc=boundary, catalog=catalog)
            if {k: v for k, v in selection.items() if k != "applicability"} != worker_recipe:
                raise ValueError("candidate_groups_require_same_calculator_recipe")
            group_applicability[group] = selection["applicability"]
    # Capture before hashing. The isolated interpreter checks the same files
    # on either side of loading, before publishing any per-frame cache entry.
    try:
        stamps = artifact_stats(recipe)
    except FileNotFoundError:
        # Let recipe validation report which registered component is absent.
        stamps = None
    identity = verify_recipe(recipe)
    if stamps is None or stamps != artifact_stats(recipe):
        raise ValueError("local_mlip_artifacts_changed_during_verification")
    if arguments.get("expected_weight_sha256", identity["weights_sha256"]) != identity["weights_sha256"]:
        raise ValueError("selected_weight_fingerprint_mismatch")
    steps = arguments.get("steps", 20)
    fmax = arguments.get("fmax", 0.08)
    if type(steps) is not int or not 0 <= steps <= 50:
        raise ValueError("local_relaxation_steps_must_be_0_to_50")
    if isinstance(fmax, bool) or not isinstance(fmax, int | float) or not 0 < fmax <= 1:
        raise ValueError("local_relaxation_fmax_out_of_range")
    output = None
    if relax:
        requested = Path(arguments["output"]).expanduser()
        if project:
            requested = root / requested
        if requested.is_symlink():
            raise ValueError("local_output_exists")
        output = requested.resolve(strict=False)
        if not output.is_relative_to(root) or not output.parent.is_dir():
            raise ValueError("local_output_must_be_in_existing_project_directory")
        if output.exists():
            raise ValueError("local_output_exists")
        output_format = "traj" if output.suffix.lower() == ".traj" else "extxyz"
        # ASE 3.29 extxyz._make_move_mask silently skips FixScaled. Its
        # direct-coordinate axes need not coincide with Cartesian axes.
        if output_format == "extxyz" and any(
            not isinstance(c, (FixAtoms, FixCartesian)) for frame in frames for c in frame.constraints
        ):
            raise ValueError("local_constraints_require_ase_traj_output")
    result = {
        "status": "preview",
        "execution_site": "local",
        "selection": recipe,
        "structure": str(source),
        "input_sha256": source_hash,
        "input_hash": source_hash,
        "frame_count": len(frames),
        "requested_threads": int(env["CHEM_MLIP_THREADS"]),
        "device": recipe["device"],
        "charge": charge,
        "multiplicity": multiplicity,
        "external_field": arguments.get("external_field"),
        "optimizer": {
            "id": "FIRE" if relax else "none",
            "steps": steps if relax else 0,
            "fmax_ev_per_angstrom": fmax if relax else None,
        },
        "publication_ready": False,
        "can_promote_to_success": False,
        "source_mode": "preview",
        "backend": "local",
        "execution_requested": not arguments.get("dry_run", True),
        "execution_performed": False,
        "process_started": False,
        "execution_completed": False,
        "output_parsed": False,
        "integrity_passed": False,
    }
    if output:
        result["output_format"] = output_format
    if arguments.get("dry_run", True):
        return result
    if not Path(recipe["python"]).is_absolute():
        return {
            **result, "status": "failed", "source_mode": "unknown",
            "blockers": ["local_mlip_runtime_unavailable"],
        }
    if policy and "symprec_A" in policy and len(frames) > 1:
        result["initial_equivalence"] = equivalence(frames, policy)
    if not os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT"):
        raise ValueError("CHEM_COMPUTE_EVIDENCE_ROOT_required")
    evidence = Path(os.environ["CHEM_COMPUTE_EVIDENCE_ROOT"]).expanduser().resolve()
    payload = {
        **recipe,
        "adaptive_scan": scan if scan and scan.get("adaptive") else None,
        "capture_trajectory": policy is not None and relax,
        "threads": result["requested_threads"],
        "charge": charge,
        "multiplicity": multiplicity,
        "external_field": arguments.get("external_field", [0.0, 0.0, 0.0]),
        "optimizer_id": "FIRE" if relax else "none",
        "content_identity": True,
        "compact_worker_records": True,
        "max_steps": steps,
        "fmax_ev_per_angstrom": fmax,
        "candidates": [
            {
                "candidate_id": f"frame-{index + frame_offset}",
                "encoded_frame": encode(scan_origin if scan else frame),
                **({"positions": positions[index]} if scan else {}),
            }
            for index, frame in enumerate(frames)
        ],
        "record_stress": bool(arguments.get("record_stress")),
    }
    if frame_range is not None:
        result["frame_range"] = {"offset": frame_offset, "count": len(frames)}
    if scan and scan.get("surface_steps") and scan_origin is not None:
        from chem_compute_ml.adsorption import groups, unwrap

        ids, _, _, normal = groups(frames[0], policy)
        payload["rigid"] = dict(
            indices=ids, normal=normal.tolist(), masses=scan_origin.get_masses()[ids].tolist(),
            image_shifts=(scan_origin.positions[ids] - unwrap(scan_origin, ids)).tolist(),
        )
    if arguments.get("checkpoint"):
        if not relax and not scan:
            # Bind scores to the input without importing ASE on warm worker hits.
            for candidate, frame in zip(payload["candidates"], frames, strict=True):
                candidate["geometry_sha256"] = hashlib.sha256(
                    json.dumps(ordered_geometry(frame), sort_keys=True).encode()
                ).hexdigest()
        key = hashlib.sha256(
            json.dumps(
                [
                    "ordered_ase_inputs_v2",
                    {
                        k: v
                        for k, v in payload.items()
                        if k not in ("candidates", "adaptive_scan", "rigid", "optimizer_id", "applicability",
                                     "capture_trajectory", "max_steps", "fmax_ev_per_angstrom")
                    },
                    identity,
                    hashlib.sha256(
                        Path(__file__).with_name("local_worker.py").read_bytes()
                    ).hexdigest(),
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        checkpoint = evidence / "mlip" / key
        if not checkpoint.resolve().is_relative_to(evidence):
            raise ValueError("checkpoint_outside_evidence_root")
        checkpoint.mkdir(exist_ok=True, parents=True)
        payload["checkpoint_dir"] = str(checkpoint)
        if limit is not None:
            payload["max_new_frames"] = limit
        result["checkpoint_dir"] = str(checkpoint)
    # Timestamps guard this load only. A restored, byte-identical checkpoint
    # can reuse scores after SHA-256 verification.
    payload["verified_artifacts"] = stamps
    input_text = json.dumps(payload, allow_nan=False)
    timeout = min(max(int(arguments.get("timeout_seconds", 600)), 1), 1800)
    # Once dispatched, leave launch status unknown until the runner returns.
    execution.clear()
    try:
        completed = run_local_process(
            [recipe["python"], "-I", str(Path(__file__).with_name("local_worker.py"))],
            input_text=input_text,
            timeout=timeout,
            env=env,
            cwd=root,
        )
    except (FileNotFoundError, PermissionError) as exc:
        return {
            **result, "status": "failed", "source_mode": "unknown",
            "failure_class": type(exc).__name__, "blockers": ["local_mlip_runtime_unavailable"],
        }
    execution.update(process_started=True, execution_performed=True)
    result.update(
        {
            "exit_code": completed.returncode,
            "stderr_tail": completed.stderr[-4000:],
            "source_mode": "real.local",
            **execution,
        }
    )
    try:
        computed = parse_json_record(completed.stdout)
    except (ValueError, RecursionError):
        computed = None
    if not isinstance(computed, dict):
        return {**result, "status": "failed", "blockers": ["local_worker_invalid_json"]}
    _verify_source_after_worker(source, source_hash, snapshot)
    if identity != verify_recipe(recipe):
        raise ValueError("local_inference_inputs_changed")
    if computed.get("status") == "budget_exhausted" and not completed.returncode:
        return {
            **result,
            **computed,
            "status": "partial",
            "blockers": ["new_frame_budget_exhausted"],
            "files_written": bool(computed["new_frames"]),
            "resume": "Repeat with the same input and checkpoint=true. Rankings require all frames.",
        }
    if completed.returncode or computed.get("status") != "ok":
        missing = computed.get("error_type") in {"ModuleNotFoundError", "PackageNotFoundError", "ImportError"}
        return {
            **result, "status": "failed", "worker_error": computed,
            "blockers": ["local_mlip_dependency_unavailable" if missing else "local_mlip_worker_failed"],
        }
    rows = computed["records"]
    for index, row in enumerate(rows):
        if "reused_record_index" in row:
            original = row.pop("reused_record_index")
            if type(original) is not int or not 0 <= original < index or "geometry" in row:
                raise ValueError("local_worker_invalid_record_alias")
            rows[index] = {**rows[original], **row}
    if scan and scan.get("adaptive"):
        scan = {
            **scan,
            "perturbations": [*scan.get("perturbations", []), *computed.get("refined", [])],
        }
        offsets = {int(i): float(z) for i, z in computed["sampled_offsets"].items()}
        if len(rows) > scan["budget"] or len(rows) != len(offsets) + len(
            scan.get("perturbations", [])
        ):
            raise ValueError("adaptive_scan_count_mismatch")
        result["frame_count"] = len(rows)
        frames.extend(frames[0].copy() for _ in range(len(rows) - len(frames)))
    if len(rows) != len(frames) or [row["candidate_id"] for row in rows] != [
        f"frame-{i + frame_offset}" for i in range(len(frames))
    ]:
        raise ValueError("local_worker_candidate_set_mismatch")
    energies = []
    for index, (row, atoms) in enumerate(zip(rows, frames, strict=True)):
        energy, forces = row["energy_ev"], row["forces_ev_per_angstrom"]
        if (
            not finite_json_number(energy)
            or not raw_prediction(row, len(atoms))
        ):
            raise ValueError("local_worker_invalid_energy_or_forces")
        energies.append(energy)
        row["force_max_ev_per_angstrom"] = max(math.hypot(*f) for f in forces)
        geometry = row["geometry"]
        row_symbols, row_pbc = atoms.get_chemical_symbols(), atoms.pbc.tolist()
        if geometry["species"] != row_symbols or geometry["pbc"] != row_pbc:
            raise ValueError("local_worker_changed_composition_or_boundary")
        positions_out = np.asarray(geometry["positions_angstrom"], dtype=float)
        if (
            positions_out.shape != (len(atoms), 3) or not np.isfinite(positions_out).all()
            or not np.array_equal(geometry["cell_angstrom"], atoms.cell.array)
            or (not relax and not scan and not np.array_equal(positions_out, atoms.positions))
        ):
            raise ValueError("local_worker_invalid_geometry")
        if arguments.get("record_stress"):
            stress = row.get("stress_tensile_ev_per_angstrom3")
            if not isinstance(stress, list) or len(stress) != 6 or not all(map(finite_json_number, stress)):
                raise ValueError("local_mlip_invalid_tensile_stress")
        initial = atoms.copy()
        if scan and not relax:
            initial.positions[:] = geometry["positions_angstrom"]
        row["constraints_sha256"] = hashlib.sha256(constraints(atoms).encode()).hexdigest()
        row["weight_ref"] = recipe["weight_ref"]
        row["weights_sha256"] = identity["weights_sha256"]
        for key in ("head", "model_modal"):
            if recipe.get(key) is not None:
                row[key] = recipe[key]
        if "config_sha256" in identity:
            row["config_sha256"] = identity["config_sha256"]
        for key in ("charge", "multiplicity", "external_field"):
            if arguments.get(key) is not None or not any(row_pbc):
                row[key] = payload[key]
        row["applicability"] = recipe["applicability"]
        if candidate_groups is not None:
            group = candidate_groups[index]
            row.update(comparison_group=group, applicability=group_applicability[group])
        row["model"] = recipe["model_id"]
        row["status"] = "ok"
        cast(Any, atoms.set_positions)(geometry["positions_angstrom"], apply_constraint=False)
        active_forces = np.array(forces, dtype=float)
        row["force_basis"] = "raw"
        mask = np.ones((len(atoms), 3), dtype=bool)
        projected = optimizer_constraints(atoms)
        for constraint in projected:
            constraint.adjust_forces(atoms, active_forces)
        # Recheck the scope even for warm checkpoints. ASE's zero projected
        # gradient on an entirely fixed frame is not a relaxation result.
        if relax and all(isinstance(c, (FixAtoms, FixCartesian, FixedLine, FixedPlane)) for c in projected):
            dof = 3 * len(atoms) - sum(int(c.get_removed_dof(atoms)) for c in projected)
            row["optimizer_active_dof"] = dof
            row["optimizer_convergence_scope"] = (
                "unconstrained" if dof == 3 * len(atoms)
                else "active_subspace_only" if dof else "no_active_dof"
            )
            if dof == 0:
                row["optimizer_reported_converged"] = row.get("optimizer_converged")
                row["optimizer_converged"] = None
        if any(isinstance(c, FixScaled) for c in atoms.constraints):
            row["active_projection"] = "orthogonal_cartesian_displacement_subspace"
            row["optimizer_active_force_max_ev_per_angstrom"] = float(
                np.linalg.norm(active_forces, axis=1).max()
            )
        for constraint in atoms.constraints:
            if isinstance(constraint, FixAtoms):
                mask[constraint.get_indices()] = False
            elif isinstance(constraint, (FixScaled, FixCartesian)):
                mask[constraint.get_indices()] &= ~constraint.mask
        # One mask can express either set of axes, never their general intersection.
        direct = all(isinstance(c, (FixAtoms, FixScaled)) for c in atoms.constraints)
        if direct or all(isinstance(c, (FixAtoms, FixCartesian)) for c in atoms.constraints):
            from chem_compute_ml.aligned_validation import digest

            row["active_mask"] = mask.tolist()
            row["mask_basis"] = "direct" if direct else "cartesian"
            row["initial_hash"] = digest(
                dict(
                    geometry=dict(
                        species=row_symbols,
                        cell_angstrom=initial.cell.tolist(),
                        positions_angstrom=initial.positions.tolist(),
                        pbc=row_pbc,
                    ),
                    active_mask=row["active_mask"],
                    # ABC partial masks are Direct. The same flags in Cartesian
                    # axes may describe a different subspace on a skew cell.
                    **({"mask_basis": "cartesian"}
                       if not direct and (mask.any(axis=1) & ~mask.all(axis=1)).any() else {}),
                )
            )
        if policy is not None:
            row["adsorption"] = describe(atoms, policy)
            row["bonds"] = (
                row["adsorption"]["bonds"]
                if "bonds" not in row["adsorption"]["incomplete"]
                else None
            )
            row["force_metrics"] = force_metrics(atoms, policy, forces, active_forces=active_forces)
            if relax:
                snapshots = row.pop("snapshots", [])
                first = snapshots[0] if snapshots else {}
                if first.get("raw_forces") is not None and np.array_equal(
                    first["positions"], initial.positions
                ):
                    row["initial_force_metrics"] = force_metrics(initial, policy, first["raw_forces"])
                    row["initial_observation"] = {
                        "force_basis": "raw",
                        "forces_ev_per_angstrom": first["raw_forces"],
                        "energy_ev": first.get("energy_ev"),
                    }
                health = trajectory(initial, atoms, policy, snapshots)
                changes={c for event in health["events"] for c in event["changes"]}
                health["review"]=dict(
                    action="retain_changed_endpoint_separately" if not health["retain_original_label"]
                    else "retain_for_contact_review" if not health["contact_history_complete"]
                    else "retain_initial_and_migrated_sites" if changes.intersection({"site_migration","anchor_switch","contact_loss_check_desorption"})
                    else "retain_pending_independent_dft",
                    changes=sorted(changes),
                    force_actions=row["force_metrics"]["advice"],
                    model_agreement="not_evaluated",
                    stability_verified=False)
                row["trajectory"] = health
                row["dissociated"] = (
                    any("dissociation" in event["changes"] for event in health["events"])
                    if row["bonds"] is not None
                    else None
                )
                row["source_candidate_id"] = row["candidate_id"]
                if not health["retain_original_label"]:
                    row["candidate_id"] += "-" + health["identity"]
                    row["excluded_from_target"] = True
                    atoms.info["identity"] = health["identity"]
                atoms.info["candidate_id"] = row["candidate_id"]
        row["active_force_max_ev_per_angstrom"] = float(np.linalg.norm(active_forces, axis=1).max())
        row["active_forces_ev_per_angstrom"] = active_forces.tolist()
        row["force_max_scope"] = "all_atoms_raw"
        row["geometry_sha256"] = hashlib.sha256(
            json.dumps(geometry, sort_keys=True).encode()
        ).hexdigest()
        if "initial_observation" in row:
            row["initial_observation"]["initial_hash"] = row.get("initial_hash")
    eligible = [i for i, r in enumerate(rows) if not r.get("excluded_from_target")]
    rankings = {}
    for index in sorted(eligible, key=energies.__getitem__):
        rankings.setdefault(rows[index].get("comparison_group"), []).append(index)
    minima = {group: energies[indices[0]] for group, indices in rankings.items()}
    for row in rows:
        row["relative_energy_ev"] = (
            row["energy_ev"] - minima[row.get("comparison_group")]
            if not row.get("excluded_from_target") else None
        )
    if scan:
        from chem_compute_ml.adsorption_scan import (
            FIXED_COORDINATE_TOLERANCE,
            evaluate_scan,
            frozen_fractional_shift,
        )
        from chem_compute_ml.aligned_validation import digest

        scan_rows = rows
        if scan.get("adaptive"):
            order = sorted(offsets, key=offsets.get)
            scan_rows = [rows[i] for i in order] + [
                r for i, r in enumerate(rows) if i not in offsets
            ]
            scan = {**scan, "offsets_A": [offsets[i] for i in order]}
        if scan_origin is not None:
            for row in scan_rows:
                if row.get("mask_basis") == "cartesian":
                    # Scan positions are unwrapped displacements from scan_origin.
                    delta = np.asarray(row["geometry"]["positions_angstrom"]) - scan_origin.positions
                    frozen = ~np.asarray(row["active_mask"])
                    drift = float(np.max(np.abs(delta[frozen]), initial=0.0))
                    row.update(scan_fixed_cartesian_shift_angstrom=drift,
                               scan_constraint_compatible=drift <= FIXED_COORDINATE_TOLERANCE)
                elif "active_mask" in row:
                    shift = frozen_fractional_shift(
                        scan_origin, row["geometry"]["positions_angstrom"], row["active_mask"]
                    )
                    row.update(scan_fixed_fractional_shift=shift,
                               scan_constraint_compatible=shift <= FIXED_COORDINATE_TOLERANCE)
        reviewed = evaluate_scan(scan_rows, scan)
        if scan_origin is not None and all("active_mask" in row for row in scan_rows):
            origin_geometry = dict(
                species=symbols,
                cell_angstrom=scan_origin.cell.tolist(),
                positions_angstrom=scan_origin.positions.tolist(),
                pbc=pbc,
            )
            reviewed.update(
                origin_sha256=digest(dict(geometry=origin_geometry, active_mask=rows[0]["active_mask"])),
                recipe_sha256=digest([policy, arguments["height_scan"]]),
                weight_ref=recipe["weight_ref"],
                weights_sha256=identity["weights_sha256"],
            )
        result["height_scan"] = reviewed
    result["evaluated_thread_counts"] = evaluated_thread_counts(rows)
    if relax and "initial_equivalence" in result:
        result["final_equivalence"] = equivalence(frames, policy)
        if result["initial_equivalence"]["status"] == result["final_equivalence"]["status"] == "ok":
            representatives = {group[0] for group in result["initial_equivalence"]["groups"]}
            targets = [
                group
                for group in result["final_equivalence"]["groups"]
                if representatives.intersection(group)
            ]
            result["initial_groups_merged_fraction"] = 1 - len(targets) / len(representatives)
    if output:
        # ASE would otherwise serialize the input SinglePointCalculator at
        # the *new* coordinates. MACE REF_* labels live outside that calculator.
        for frame in frames:
            for name in (
                "REF_energy", "REF_forces", "REF_stress", "REF_virials",
                "config_weight", "label_digest", "mlp_energy_ev",
            ):
                frame.info.pop(name, None)
                frame.arrays.pop(name, None)
            frame.info["label_status"] = "unlabeled"
        if output_format == "traj":
            # Atoms.copy detaches any input calculator, including stale labels.
            binary = io.BytesIO()
            write(binary, [frame.copy() for frame in frames], format="traj")
            data = binary.getvalue()
            restored = read(io.BytesIO(data), index=":", format="traj")
            if len(restored) != len(frames) or any(
                constraints(before) != constraints(after) or before != after or after.calc is not None
                for before, after in zip(frames, restored, strict=True)
            ):
                raise ValueError("local_trajectory_roundtrip_mismatch")
        else:
            destination = io.StringIO()
            write(destination, frames, format="extxyz", write_results=False)
            data = destination.getvalue().encode()
        publish_new_bytes(output, data)
        result["output"] = str(output)
        result["output_sha256"] = hashlib.sha256(data).hexdigest()
    result.update(
        {
            "status": "ok",
            "records": rows,
            "package_version": computed["package_version"],
            "device": computed.get("device", recipe["device"]),
            "requested_device": computed.get("requested_device", recipe["device"]),
            "mps_fallback": computed.get("mps_fallback", recipe["mps_fallback"]),
            "model_identity": identity,
            "runtime_resources": computed.get("runtime_resources"),
            "worker_peak_rss_bytes": computed.get("worker_peak_rss_bytes"),
            **({"rankings_by_group": rankings} if candidate_groups is not None
               else {"ranking": rankings.get(None, [])}),
            "model_load_seconds": computed.get("model_load_seconds"),
            "model_loaded": computed.get("model_loaded"),
            "checkpoint_wait_seconds": computed.get("checkpoint_wait_seconds"),
            "rejected_checkpoint_ids": computed.get("rejected_checkpoint_ids", []),
            "calculator_evaluations": sum(row.get("calculator_evaluations", 0) for row in rows),
            "initial_scores_reused": sum(bool(row.get("initial_score_reused")) for row in rows),
            "reused_frames": sum(bool(row.get("reused")) for row in rows),
            "new_frames": sum(not bool(row.get("reused")) for row in rows),
            "execution_completed": True,
            "output_collected": True,
            "output_parsed": True,
            "output_hash": hashlib.sha256(completed.stdout.encode()).hexdigest(),
            "integrity_passed": True,
            "files_written": output is not None
            or bool(arguments.get("checkpoint") and any(not row.get("reused") for row in rows)),
        }
    )
    if arguments.get("compact"):
        try:
            _compact_records(
                result, evidence, atomic_archive=arguments.get("atomic_archive", False), summary=summary
            )
        except (OSError, ValueError) as exc:
            # Preserve parsed scores and an already published relaxation when
            # the optional details file could not be saved.
            result.update(status="partial", compact_error=str(exc))
    return result


def _adsorption_summary(row):
    """Keep actionable comparisons in compact receipts, leaving atom arrays on disk."""

    def endpoint(geometry, metrics):
        values = {
            key: geometry[key]
            for key in (
                "com_height_A",
                "min_distance_A",
                "coordination",
                "denticity",
                "site_offset_A",
                "tilt_deg",
                "incomplete",
            )
        }
        if metrics is None:
            return {**values, "force_status": "unavailable"}
        for basis in ("raw", "active"):
            part = metrics[basis]
            values[basis] = {
                "normal": part["normal"],
                "parallel": part["parallel"],
                "torque_eV": part["torque_eV"],
                "internal_max": part["internal_max"],
                "net": part["net"],
                "all_max": part["all"]["max"],
                "all_max_atom": part["all"]["atom"],
                "adsorbate_max": part["adsorbate"]["max"],
                "adsorbate_max_atom": part["adsorbate"]["atom"],
                "adsorbate_mean": part["adsorbate"]["mean"],
                "adsorbate_rms": part["adsorbate"]["rms"],
                "adsorbate_std": part["adsorbate"]["std"],
                "slab_max": part["slab"]["max"],
                "slab_max_atom": part["slab"]["atom"],
            }
        return {**values, "force_unit": metrics["force_unit"], "advice": metrics["advice"]}

    current = endpoint(row["adsorption"], row["force_metrics"])
    health = row.get("trajectory")
    if health is None:
        return {"initial": current}
    return {
        "initial": endpoint(health["initial"], row.get("initial_force_metrics")),
        "final": current,
        "trajectory": {
            **{
                key: health[key]
                for key in (
                    "identity",
                    "review",
                    "retain_original_label",
                    "needs_dft",
                    "height_change_A",
                    "force_drop_fraction",
                    "active_force_endpoints_eV_A",
                    "endpoint_pair_sha256",
                    "endpoint_contact_state",
                    "endpoint_graph_matches_initial",
                    "endpoint_has_more_fragments",
                    "contact_history_complete",
                    "site_migration_A",
                    "orientation_change_deg",
                    "substrate_rmsd_A",
                    "adsorbate_rmsd_A",
                )
            },
            "changes": sorted({c for event in health["events"] for c in event["changes"]}),
        },
    }


def _compact_agreement(agreement: dict[str, Any], *, evidence: Path) -> dict[str, Any]:
    from chem_compute_ml.atomic_results import _publish

    omitted = (
        "physical_agreement", "comparisons", "unmatched_candidate_refs", "unmatched_candidate_ids",
        "retain_candidate_ids", "opposite_normal_ids", "top_k_union",
    )
    payload = json.dumps(agreement, allow_nan=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    evidence.mkdir(exist_ok=True, parents=True)
    path = evidence / f"mlip-agreement-{digest}.json"
    with tempfile.NamedTemporaryFile(dir=evidence, prefix="mlip-agreement-", suffix=".pending") as stream:
        stream.write(payload)
        _publish(stream, path, digest)
    return {
        **{key: value for key, value in agreement.items() if key not in omitted},
        **{f"{key}_count": len(agreement.get(key, ())) for key in omitted},
        "details_path": str(path),
        "details_sha256": digest,
    }


def _compact_records(result: dict[str, Any], evidence: Path, *, atomic_archive=False, summary=False) -> None:
    from chem_compute_ml.atomic_results import _publish, write_atomic_results

    rows = result["records"]
    evidence.mkdir(exist_ok=True, parents=True)
    if atomic_archive:
        result["atomic_archive"] = write_atomic_results(rows, evidence, scope={
            k: result[k] for k in (
                "model_identity", "requested_threads", "optimizer", "charge", "multiplicity", "external_field",
            )
            if k in result
        })
    # Summary replays differ in worker timing and cache hits. Keep those
    # counters on the invocation so the scientific detail file can be shared.
    transient = {
        "wall_seconds", "cpu_seconds", "original_wall_seconds", "reused",
        "calculator_evaluations", "initial_score_reused",
    }
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=evidence, prefix="mlip-", suffix=".pending") as stream:
        stream.write(b"[")
        digest.update(b"[")
        for index, row in enumerate(rows):
            if summary:
                row = {k: v for k, v in row.items() if k not in transient}
            payload = (b"," if index else b"") + json.dumps(
                row, allow_nan=False, separators=(",", ":"), sort_keys=summary,
            ).encode()
            stream.write(payload)
            digest.update(payload)
        stream.write(b"]")
        digest.update(b"]")
        path = evidence / f"mlip-scores-{digest.hexdigest()}.json"
        _publish(stream, path, digest.hexdigest())
    result.update(
        {
            "details_path": str(path),
            "details_sha256": digest.hexdigest(),
            "files_written": True,
        }
    )
    if summary:
        for key in ("wall_seconds", "cpu_seconds"):
            if all(key in row for row in rows):
                result[f"frame_{key}"] = math.fsum(row[key] for row in rows)
        if "atomic_archive" in result:
            archive = result["atomic_archive"]
            archive["frame_count"] = len(archive.pop("frames"))
        result["result_view"] = "summary"
        result["ranked_count"] = len(result.pop("ranking", []))
        if ranked_groups := result.pop("rankings_by_group", None):
            result["ranked_count"] = sum(map(len, ranked_groups.values()))
            result["ranked_group_counts"] = {group: len(indices) for group, indices in ranked_groups.items()}
        result["record_count"] = len(rows)
        del result["records"]
        return
    result["records"] = [
        {
            k: v
            for k, v in row.items()
            if k
            not in (
                "geometry",
                "active_mask",
                "forces_ev_per_angstrom",
                "active_forces_ev_per_angstrom",
                "fractional_coordinates",
                "force_metrics",
                "initial_force_metrics",
                "initial_observation",
                "trajectory",
                "adsorption",
            )
        }
        for row in rows
    ]
    for short, row in zip(result["records"], rows, strict=True):
        if "adsorption" in row:
            short["adsorption_summary"] = _adsorption_summary(row)
