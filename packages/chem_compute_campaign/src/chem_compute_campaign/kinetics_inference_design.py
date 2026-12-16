"""Local prospective information from independently measured candidate conditions."""

import math

import numpy as np

from .kinetics_inference_forward import predict, prepare
from .kinetics_inference_inputs import InferenceInput


def prepare_candidate(candidate, design, specification, training):
    template = training[candidate.training_template]
    document = template.model_dump(mode="json", exclude_none=True)
    document["id"] = candidate.id
    network = document["network"]
    che = document.get("che")
    grid = document.get("potential_response")
    if candidate.ph is not None and che is None:
        raise ValueError("candidate_pH_requires_CHE")
    if candidate.potential_v is not None and che is None and grid is None:
        raise ValueError("candidate_potential_requires_electrochemical_model")
    temperature = candidate.temperature_k or network["steps"][0]["temperature_k"]
    if grid and temperature != grid["temperature_k"]:
        raise ValueError("candidate_temperature_requires_energy_grid_at_that_temperature")
    for record in [*network["species"].values(), *network["steps"]]:
        record["temperature_k"] = temperature
    electrochemical = che or grid
    if electrochemical:
        electrochemical["temperature_k"] = temperature
        if candidate.potential_v is not None:
            electrochemical["potential_v"] = candidate.potential_v
        if candidate.ph is not None:
            electrochemical["ph"] = candidate.ph
    if candidate.correlation is not None:
        document["observation_correlation"] = candidate.correlation
    observations = document["observations"]
    names = {row["id"] for row in observations}
    if (candidate.observation_times_s.keys() | candidate.measurement_sigmas.keys()) - names:
        raise ValueError("candidate_unknown_observation_id")
    for row in observations:
        key, time = row["id"], row["time"]
        if key in candidate.observation_times_s:
            if time["mode"] != "instantaneous":
                raise ValueError("candidate_time_override_requires_instantaneous_observation")
            time["end_s"] = candidate.observation_times_s[key]
        row["noise"]["sigma"] = candidate.measurement_sigmas.get(key, row["noise"]["sigma"])
        # A prospective plan has no observed outcome. The solver only reads the design.
        row["value"] = 1.0
    network["time_s"] = max(row["time"]["end_s"] for row in observations)
    network["sample_times_s"] = []
    coordinates = dict(
        temperature_k=temperature,
        potential_v=electrochemical["potential_v"] if electrochemical else None,
        ph=che["ph"] if che else None,
        observation_time_s=[row["time"]["end_s"] for row in observations],
    )
    for axis in ("temperature_k", "potential_v", "ph", "observation_time_s"):
        limits = getattr(design, axis)
        values = coordinates[axis] if axis == "observation_time_s" else [coordinates[axis]]
        if limits and any(v is None or not limits.lower <= v <= limits.upper for v in values):
            raise ValueError(f"candidate_outside_declared_range:{axis}")
    spec = InferenceInput.model_validate(
        dict(
            parameters=[p.model_dump() for p in specification.parameters],
            conditions=[document],
        )
    )
    return prepare(spec)[candidate.id], coordinates


def candidate_prediction(entry, parameters, values, solve):
    result = predict(entry, parameters, values, solve)
    rows = []
    for observation, prediction in zip(
        entry.specification.observations, result["observations"], strict=True
    ):
        check = prediction["steady_check"]
        if check and check["status"] != "within_tolerance":
            raise ValueError("candidate_steady_window_unresolved")
        value = prediction["predicted"]
        if observation.noise.model == "log_gaussian":
            value = math.log(value)
        rows.append(value / observation.noise.mean_sigma)
    return entry.whiten(rows)


def information_gain(training, candidate, cutoff):
    _, before, directions = np.linalg.svd(
        training, full_matrices=training.shape[0] < training.shape[1]
    )
    after = np.linalg.svd(np.vstack((training, candidate)), compute_uv=False)
    before_rank = int(np.count_nonzero(before > cutoff))
    after_rank = int(np.count_nonzero(after > cutoff))
    full = before_rank == training.shape[1]
    return dict(
        training_rank=before_rank,
        augmented_rank=after_rank,
        rank_gain=after_rank - before_rank,
        training_nullspace_information=float(
            np.linalg.norm(candidate @ directions[before_rank:].T) ** 2
        ),
        smallest_augmented_singular_value=float(after[-1])
        if len(after) == training.shape[1]
        else 0.0,
        log_determinant_gain=float(2 * (np.log(after).sum() - np.log(before).sum()))
        if full
        else None,
    )
