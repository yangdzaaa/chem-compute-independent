"""Resumable comparisons of different periodic repeats of one model."""

import math
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import Field

from .kinetic_handoff import Input
from .lattice_kmc_diagnostics import diagnostic_digest
from .lattice_kmc_model import Model, PeriodicLattice, Seed, digest
from .lattice_kmc_sampling import ReviewTolerance, compare_windows

SIZE_CHECKPOINT = "chem.compute.lattice-kmc-size-checkpoint.v1"


class Repeat(Input):
    shape: list[Annotated[int, Field(gt=0)]] = Field(min_length=1, max_length=3)
    seeds: list[Seed] = Field(min_length=1, max_length=128)


class SizeStudy(Input):
    larger: list[Repeat] = Field(min_length=1, max_length=7)
    tolerance: ReviewTolerance


class SizeCheckpoint(Input):
    contract_version: Literal[SIZE_CHECKPOINT]
    study_sha256: str
    cases: list[dict] = Field(min_length=2, max_length=8)
    payload_sha256: str


def _size_models(model, study):
    lattice = model.lattice
    if not isinstance(lattice, PeriodicLattice) or not any(lattice.periodic):
        raise ValueError("lattice_size_study_requires_periodic_lattice")
    if lattice.initial_overrides:
        raise ValueError("lattice_size_study_requires_basis_initial_state")
    previous = lattice.shape
    used = set(model.seeds)
    yield model
    for repeat in study.larger:
        if (
            len(repeat.shape) != len(previous)
            or any(a < b for a, b in zip(repeat.shape, previous, strict=True))
            or math.prod(repeat.shape) <= math.prod(previous)
        ):
            raise ValueError("lattice_size_study_shapes_must_increase")
        if used.intersection(repeat.seeds) or len(set(repeat.seeds)) != len(repeat.seeds):
            raise ValueError("lattice_size_study_seeds_must_be_independent")
        used.update(repeat.seeds)
        previous = repeat.shape
        repeated = lattice.model_copy(update={"shape": repeat.shape})
        yield model.model_copy(update={"lattice": repeated, "seeds": repeat.seeds})


def run_size_study(model: Model, options, checkpoint, run_single, compact):
    study = options.size_study
    models = list(_size_models(model, study))
    identity = digest(
        {"document": model.model_dump(mode="json"), "study": study.model_dump(mode="json")}
    )
    if checkpoint is None:
        checkpoints = [None] * len(models)
    else:
        if isinstance(checkpoint, dict) and checkpoint.get("contract_version") != SIZE_CHECKPOINT:
            raise ValueError(
                "lattice_size_checkpoint_version_mismatch_rerun_original_document_without_checkpoint"
            )
        value = SizeCheckpoint.model_validate(checkpoint)
        if value.payload_sha256 != digest(value.model_dump(exclude={"payload_sha256"})):
            raise ValueError("lattice_size_checkpoint_integrity_mismatch")
        if value.study_sha256 != identity or len(value.cases) != len(models):
            raise ValueError("lattice_size_checkpoint_model_mismatch")
        if any(
            child.get("input_sha256") != diagnostic_digest(case, options.diagnostics)
            for case, child in zip(models, value.cases, strict=True)
        ):
            raise ValueError("lattice_size_checkpoint_case_identity_mismatch")
        checkpoints = value.cases
    comparison_only = options.model_copy(
        update={"include_checkpoint": True, "detail": "summary", "row_offset": 0}
    )
    cases = []
    for index, (case, ckpt) in enumerate(zip(models, checkpoints, strict=True)):
        case_options = comparison_only
        if index == 0 and options.detail == "replicas":
            case_options = comparison_only.model_copy(update={"detail": "replicas"})
        try:
            result = run_single(case, case_options, ckpt)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(
                f"lattice_size_case_failed:index={index}:shape={case.lattice.shape}:{exc}"
            ) from exc
        cases.append(result)
    complete = all(case["status"] == "complete" for case in cases)
    result = cases[0].copy()
    result.pop("checkpoint", None)
    if not complete or options.include_checkpoint:
        payload = {
            "contract_version": SIZE_CHECKPOINT,
            "study_sha256": identity,
            "cases": [case["checkpoint"] for case in cases],
        }
        result["checkpoint"] = {**payload, "payload_sha256": digest(payload)}
    result["status"] = "complete" if complete else "partial"
    result["finite_size"] = {
        "status": result["status"],
        "cases": [
            {
                "shape": case_model.lattice.shape,
                "site_count": case["lattice"]["site_count"],
                "status": case["status"],
                "seeds": list(case_model.seeds),
                "events_total": sum(row["events_total"] for row in case["replicas"]),
                "trajectory_time_range_s": [
                    min(row["trajectory_time_s"] for row in case["replicas"]),
                    max(row["trajectory_time_s"] for row in case["replicas"]),
                ],
                "production_samples": case["windows"]["production"]["completed_replica_count"],
                "absorbed_replica_count": sum(
                    r["absorbed_at_s"] is not None for r in case["replicas"]
                ),
                **(
                    {"initial_inventory_amount_per_site": {
                        name: spec.initial_amount / case["lattice"]["site_count"]
                        for name, spec in case_model.inventory.items()
                    }}
                    if case_model.inventory else {}
                ),
                **(
                    {"production": case["windows"]["production"]}
                    if options.detail != "compact"
                    else {}
                ),
            }
            for case_model, case in zip(models, cases, strict=True)
        ],
        "adjacent_comparisons": [
            compare_windows(
                a["windows"]["production"],
                b["windows"]["production"],
                study.tolerance,
                independent=True,
            )
            for a, b in pairwise(cases)
        ],
    }
    if model.inventory:
        result["finite_size"]["inventory_comparison_basis"] = (
            "same_cell_total_inventory_and_refill_across_sizes"
        )
    if options.detail == "compact":
        compact(result, options.row_limit, truncate_windows=True, row_offset=options.row_offset)
    return result
