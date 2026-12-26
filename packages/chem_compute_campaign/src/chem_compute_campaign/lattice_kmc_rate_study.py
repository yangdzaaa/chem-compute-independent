"""Trajectory and parameter variation for sourced MKM network samples."""

import math
from itertools import combinations
from statistics import mean, stdev, variance
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_serializer

from .kinetic_conditions import PotentialResponse
from .kinetic_handoff import Input, Name
from .lattice_kmc_diagnostics import diagnostic_digest
from .lattice_kmc_model import Seed, digest
from .lattice_kmc_size import _size_models
from .open_kinetics import OpenNetwork

VERSION = "chem.compute.lattice-kmc-rate-study-checkpoint.v2"


class RateSample(Input):
    network: OpenNetwork
    source: Name
    seeds: list[Seed] | None = Field(default=None, min_length=2, max_length=128)
    larger_seeds: list[Annotated[list[Seed], Field(min_length=2, max_length=128)]] = Field(
        default_factory=list, max_length=7
    )
    potential_response: PotentialResponse | None = None

    @model_serializer(mode="wrap")
    def serialize_grid(self, handler):
        data = handler(self)
        if self.potential_response is None:
            data.pop("potential_response", None)
        return data


class RateStudy(Input):
    samples: dict[Name, RateSample] = Field(min_length=2, max_length=8)
    seed_design: Literal["common", "independent"]
    site_type: Name
    state: Name
    exposure_rule: Name | None = None
    advance_samples: list[Name] | None = Field(default=None, min_length=1, max_length=8)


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


def _potential_signature(grid):
    return (
        grid.model_dump(exclude={"points"}),
        [point.potential_v for point in grid.points],
    )


def _sample_grid(binding, sample, key):
    reference = binding.potential_response
    override = sample.potential_response
    if override is not None and (
        reference is None or _potential_signature(override) != _potential_signature(reference)
    ):
        raise ValueError(f"lattice_rate_sample_potential_context_mismatch:{key}")
    changed = any(
        row.g_ev != binding.document.species[name].g_ev
        for name, row in sample.network.species.items()
    ) or any(
        a.forward_barrier_ev != b.forward_barrier_ev
        for a, b in zip(sample.network.steps, binding.document.steps, strict=True)
    )
    if reference is not None and changed and override is None:
        raise ValueError(f"lattice_rate_sample_requires_matching_potential_energy_grid:{key}")
    return override or reference


def _cases(model, study, sizes):
    if model.network is None:
        raise ValueError("lattice_rate_study_requires_mapped_open_network")
    if study.state not in model.site_types.get(study.site_type, ()):
        raise ValueError("lattice_rate_study_unknown_coverage_state")
    if study.exposure_rule is not None and study.exposure_rule not in model.track_exposure:
        raise ValueError("lattice_rate_study_exposure_rule_must_be_tracked")
    reference = _network_signature(model.network.document)
    used = set()
    for key, sample in sorted(study.samples.items()):
        if _network_signature(sample.network) != reference:
            raise ValueError(f"lattice_rate_sample_condition_or_network_mismatch:{key}")
        if study.seed_design == "common" and not sample.larger_seeds:
            seeds_by_size = [model.seeds if sample.seeds is None else sample.seeds]
            seeds_by_size.extend(case.seeds for case in sizes[1:])
        else:
            seeds_by_size = [sample.seeds, *sample.larger_seeds]
        if len(seeds_by_size) != len(sizes):
            raise ValueError(f"lattice_rate_study_requires_seed_set_per_size:{key}")
        binding = model.network.model_copy(
            update={
                "document": sample.network,
                "source": sample.source,
                "evidence_kind": "replay",
                "potential_response": _sample_grid(model.network, sample, key),
            }
        )
        children = []
        for index, (case, seeds) in enumerate(zip(sizes, seeds_by_size, strict=True)):
            if seeds is None:
                raise ValueError(f"lattice_rate_study_requires_disjoint_seed_sets:{key}")
            if len(seeds) < 2 or len(set(seeds)) != len(seeds):
                raise ValueError(
                    f"lattice_rate_study_requires_distinct_replicas:{key}:size={index}"
                )
            if study.seed_design == "common":
                if seeds != case.seeds:
                    raise ValueError(
                        f"lattice_rate_study_requires_same_seed_order:{key}:size={index}"
                    )
            elif used.intersection(seeds):
                raise ValueError(
                    f"lattice_rate_study_requires_disjoint_seed_sets:{key}:size={index}"
                )
            used.update(seeds)
            children.append(case.model_copy(update={"network": binding, "seeds": seeds}))
        yield key, children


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
        else "no_observed_variation"
        if between == trajectory_noise == 0
        else "unresolved_below_trajectory_noise",
        "sample_comparisons": comparisons,
    }


def run_rate_study(model, options, checkpoint, run_single):
    study = options.rate_study
    sizes = list(_size_models(model, options.size_study)) if options.size_study else [model]
    cases = dict(_cases(model, study, sizes))
    advancing = set(study.advance_samples) if study.advance_samples is not None else cases.keys()
    if advancing - cases.keys() or (
        study.advance_samples is not None and len(advancing) != len(study.advance_samples)
    ):
        raise ValueError("lattice_rate_study_advance_requires_distinct_sample_ids")
    identity = digest(
        {
            "base": diagnostic_digest(model, options.diagnostics),
            "study": study.model_dump(mode="json", exclude={"advance_samples"}),
            "sizes": [case.lattice.shape for case in sizes] if len(sizes) > 1 else None,
            "seeds": [[case.seeds for case in children] for children in cases.values()],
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
        update={"detail": "compact", "row_limit": 1, "row_offset": 0, "include_checkpoint": True}
    )
    reports = {}
    coverage = [{} for _ in sizes]
    for key, children in cases.items():
        saved = checkpoints.get(key, {"children": [None] * len(sizes)})
        if (
            set(saved) != {"children"}
            or not isinstance(saved["children"], list)
            or len(saved["children"]) != len(sizes)
        ):
            raise ValueError(f"lattice_rate_study_checkpoint_child_shape_mismatch:{key}")
        reports[key] = []
        updated = []
        for index, (case, child) in enumerate(zip(children, saved["children"], strict=True)):
            report = {
                "sample_id": key,
                "source": case.network.source,
                "network_sha256": digest(case.network.document.model_dump(mode="json")),
                "status": "pending",
                "seeds": case.seeds,
                "completed_replicas": 0,
            }
            if case.network.potential_response is not None:
                report["potential_response_sha256"] = digest(
                    case.network.potential_response.model_dump(mode="json")
                )
            if case.network.che is not None:
                report["che_sha256"] = digest(case.network.che.model_dump(mode="json"))
            if case.network.potential_protocol is not None:
                report["potential_protocol_sha256"] = digest(
                    case.network.potential_protocol.model_dump(mode="json")
                )
            reports[key].append(report)
            if key not in advancing and child is None:
                updated.append(None)
                continue
            try:
                result = run_single(
                    case,
                    controls,
                    child,
                    coverage_probe=(study.site_type, study.state),
                    exposure_probe=study.exposure_rule,
                    advance=key in advancing,
                )
            except (ValueError, ArithmeticError) as exc:
                raise ValueError(
                    f"lattice_rate_study_case_failed:sample={key}:size={index}:{exc}"
                ) from exc
            updated.append(result["checkpoint"])
            report.update(
                status=result["status"],
                completed_replicas=result["completed_replicas"],
                events_this_call=result["events_this_call"],
            )
            if result["status"] == "complete":
                coverage[index][key] = result["coverage_probe_samples"]
                report["exposure_status"] = result.get("coverage_probe_exposure_status")
                if options.detail == "replicas":
                    report["replica_coverages"] = coverage[index][key]
        checkpoints[key] = {"children": updated}
    size_reports = []
    for index, rows in enumerate(coverage):
        samples = [children[index] for children in reports.values()]
        ready = len(rows) == len(cases)
        evidence = None
        study_status = "incomplete"
        if ready:
            if all(row["exposure_status"] == "zero_exposure" for row in samples):
                study_status = "zero_exposure"
            else:
                evidence = _variation(rows, study.seed_design == "common")
                study_status = evidence["parameter_variance_status"]
        size_reports.append(
            {
                "shape": getattr(sizes[index].lattice, "shape", None),
                "samples": samples,
                "variation": evidence,
                "uncertainty_status": study_status,
            }
        )
    complete = all(len(rows) == len(cases) for rows in coverage)
    result = {
        "status": "complete" if complete else "partial",
        "scientific_qualification": "not_evaluated",
        "rate_study": {
            "seed_design": study.seed_design,
            "site_type": study.site_type,
            "state": study.state,
            "window_s": [model.equilibration_s, model.end_time_s],
            "exposure_rule": study.exposure_rule,
            "samples": size_reports[0]["samples"],
            "model": "equal-weight supplied rate samples and Monte Carlo variance of trajectory means",
            "variation": size_reports[0]["variation"],
            "uncertainty_status": size_reports[0]["uncertainty_status"],
            **({"sizes": size_reports} if len(sizes) > 1 else {}),
        },
    }
    if not complete or options.include_checkpoint:
        content = {"contract_version": VERSION, "study_sha256": identity, "cases": checkpoints}
        result["checkpoint"] = {**content, "payload_sha256": digest(content)}
    return result
