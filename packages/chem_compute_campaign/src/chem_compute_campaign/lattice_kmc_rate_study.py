"""Trajectory and parameter variation for sourced MKM network samples."""

import math
from itertools import combinations
from statistics import mean, stdev, variance
from typing import Literal

import numpy as np
from pydantic import Field

from .kinetic_handoff import Input, Name
from .lattice_kmc_diagnostics import diagnostic_digest
from .lattice_kmc_model import Seed, digest
from .open_kinetics import OpenNetwork

VERSION = "chem.compute.lattice-kmc-rate-study-checkpoint.v1"


class RateSample(Input):
    network: OpenNetwork
    source: Name
    seeds: list[Seed] | None = Field(default=None, min_length=2, max_length=128)


class RateStudy(Input):
    samples: dict[Name, RateSample] = Field(min_length=2, max_length=8)
    seed_design: Literal["common", "independent"]
    site_type: Name
    state: Name


class RateStudyCheckpoint(Input):
    contract_version: Literal[VERSION]
    study_sha256: str
    cases: dict[Name, dict] = Field(min_length=2, max_length=8)
    payload_sha256: str


def _network_signature(network):
    values = network.model_dump(
        mode="json", exclude={"time_s", "sample_times_s", "residual_tolerance_s_inv"}
    )
    for species in values["species"].values():
        species.pop("g_ev")
        species.pop("evidence")
    for step in values["steps"]:
        step.pop("forward_barrier_ev")
        step.pop("connectivity_evidence")
    return values


def _cases(model, study):
    if model.network is None:
        raise ValueError("lattice_rate_study_requires_mapped_open_network")
    if study.state not in model.site_types.get(study.site_type, ()):
        raise ValueError("lattice_rate_study_unknown_coverage_state")
    reference = _network_signature(model.network.document)
    used = set()
    for key, sample in sorted(study.samples.items()):
        if _network_signature(sample.network) != reference:
            raise ValueError(f"lattice_rate_sample_condition_or_network_mismatch:{key}")
        seeds = model.seeds if sample.seeds is None else sample.seeds
        if len(seeds) < 2 or len(set(seeds)) != len(seeds):
            raise ValueError(f"lattice_rate_study_requires_distinct_replicas:{key}")
        if study.seed_design == "common" and seeds != model.seeds:
            raise ValueError(f"lattice_rate_study_requires_same_seed_order:{key}")
        if study.seed_design == "independent" and (
            sample.seeds is None or used.intersection(seeds)
        ):
            raise ValueError(f"lattice_rate_study_requires_disjoint_seed_sets:{key}")
        used.update(seeds)
        binding = model.network.model_copy(
            update={
                "document": sample.network,
                "source": sample.source,
                "evidence_kind": "replay",
            }
        )
        yield key, model.model_copy(update={"network": binding, "seeds": seeds})


def _variation(rows, common):
    means = {key: mean(values) for key, values in rows.items()}
    within = {key: variance(values) / len(values) for key, values in rows.items()}
    comparisons = []
    noise = []
    for (left, a), (right, b) in combinations(rows.items(), 2):
        pair_variance = within[left] + within[right]
        correlation = None
        if common:
            pair_variance = variance([y - x for x, y in zip(a, b, strict=True)]) / len(a)
            if stdev(a) and stdev(b):
                correlation = float(np.corrcoef(a, b)[0, 1])
        noise.append(pair_variance / 2)
        comparisons.append(
            {
                "samples": [left, right],
                "coverage_difference": means[right] - means[left],
                "trajectory_standard_error_of_difference": math.sqrt(pair_variance),
                "trajectory_correlation": correlation,
            }
        )
    between = variance(means.values())
    trajectory_noise = mean(noise)
    return {
        "sample_means": means,
        "sample_mean_trajectory_variances": within,
        "observed_variance_between_sample_means": between,
        "estimated_trajectory_contribution_to_between_sample_variance": trajectory_noise,
        "estimated_parameter_variance": max(0.0, between - trajectory_noise),
        "parameter_variance_status": "estimated"
        if between > trajectory_noise
        else "unresolved_below_trajectory_noise",
        "sample_comparisons": comparisons,
    }


def run_rate_study(model, options, checkpoint, run_single):
    study = options.rate_study
    cases = dict(_cases(model, study))
    identity = digest(
        {
            "base": diagnostic_digest(model, options.diagnostics),
            "study": study.model_dump(mode="json"),
        }
    )
    checkpoints = {}
    if checkpoint is not None:
        saved = RateStudyCheckpoint.model_validate(checkpoint)
        if saved.payload_sha256 != digest(saved.model_dump(exclude={"payload_sha256"})):
            raise ValueError("lattice_rate_study_checkpoint_integrity_mismatch")
        if saved.study_sha256 != identity or saved.cases.keys() != cases.keys():
            raise ValueError("lattice_rate_study_checkpoint_identity_mismatch")
        checkpoints = saved.cases
    controls = options.model_copy(
        update={"detail": "compact", "row_limit": 1, "include_checkpoint": True}
    )
    reports = []
    coverage = {}
    for key, case in cases.items():
        result = run_single(
            case, controls, checkpoints.get(key), coverage_probe=(study.site_type, study.state)
        )
        checkpoints[key] = result["checkpoint"]
        reports.append(
            {
                "sample_id": key,
                "source": case.network.source,
                "network_sha256": result["open_network"]["input_sha256"],
                "status": result["status"],
                "seeds": case.seeds,
                "completed_replicas": result["windows"]["production"]["completed_replica_count"],
            }
        )
        if result["status"] == "complete":
            coverage[key] = result["coverage_probe_samples"]
            if options.detail == "replicas":
                reports[-1]["replica_coverages"] = coverage[key]
    complete = len(coverage) == len(cases)
    result = {
        "status": "complete" if complete else "partial",
        "scientific_qualification": "not_evaluated",
        "rate_study": {
            "seed_design": study.seed_design,
            "site_type": study.site_type,
            "state": study.state,
            "window_s": [model.equilibration_s, model.end_time_s],
            "samples": reports,
            "model": "equal-weight supplied rate samples and Monte Carlo variance of trajectory means",
            "variation": _variation(coverage, study.seed_design == "common") if complete else None,
        },
    }
    if not complete or options.include_checkpoint:
        content = {"contract_version": VERSION, "study_sha256": identity, "cases": checkpoints}
        result["checkpoint"] = {**content, "payload_sha256": digest(content)}
    return result
