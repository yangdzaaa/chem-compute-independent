"""Read-only log sensitivity of a signed transient gas rate to project YAML prefactors."""

import json
import math
from typing import Any, Literal

from pydantic import Field

from .cantera_archive import ArchiveReference, bind_prediction
from .cantera_project import ProjectMechanism, checked_yaml
from .cantera_rate_plot import checked_history
from .kinetic_handoff import Input, Name
from .kinetics_inference_forward import digest


class SavedRun(Input):
    prediction: dict[str, Any] | ArchiveReference = Field(
        description='Full cantera_surface required_followups[0] with history or {"archive":{"path":"run.json"}}. '
        'Pin each run with its own sources entry prediction_archive. YAML authorization remains separate.'
    )
    project_mechanism: ProjectMechanism = Field(description="Explicit project YAML path and SHA256 used for this run.")


class RateSensitivity(Input):
    """Compare a common exp(±h) scaling of one or more numeric A values at an exact recorded time."""

    baseline: SavedRun
    minus: SavedRun
    plus: SavedRun
    species: Name
    target: Literal["net_production", "net_consumption"]
    time_s: float = Field(gt=0)


def _sample(run, request, read_mechanism):
    source = run.prediction.model_dump() if isinstance(run.prediction, ArchiveReference) else run.prediction
    options, binding = bind_prediction({"prediction": source}, read_mechanism)
    raw, project = options["prediction"], run.project_mechanism
    record, times = checked_history(raw)
    if (record.mechanism != project.path or record.provenance.mechanism_file_sha256 != {project.path: project.sha256}
            or raw["provenance"].get("configuration_policy") != "sha256_bound_self_contained_project_yaml"):
        raise ValueError("cantera_project_mechanism_mismatch")
    if request.time_s not in times or request.species not in record.standard_state.gas_composition:
        raise ValueError("cantera_recorded_time_and_gas_species_required")
    model, count = checked_yaml(project, record.gas_phase, record.surface_phase, read_mechanism)
    if (not record.initial_coverages or record.units.get("coverages") != "fraction_of_surface_sites"
            or not isinstance(raw.get("reaction_equations"), list) or len(raw["reaction_equations"]) != count):
        raise ValueError("cantera_sensitivity_missing_context")
    rates = record.history[times.index(request.time_s)].rates
    signed = rates.gas_species_net_production[request.species]
    value = signed if request.target == "net_production" else -signed
    floor = rates.gas_flux_resolution[request.species]
    state = record.standard_state
    context = dict(temperature_k=record.temperature_k, gas_phase=record.gas_phase, surface_phase=record.surface_phase,
                   cantera_version=record.cantera_version, initial_coverages=record.initial_coverages,
                   standard_state=state.model_dump(), reaction_equations=raw["reaction_equations"])
    evidence = dict(project_mechanism=project.model_dump(), prediction_sha256=digest(raw),
                    raw_rate=signed, target_rate=value, resolution=floor, **binding)
    return context, json.loads(model), evidence


def _changes(base, minus, plus):
    changes = []
    step = None
    for i, (a, b, c) in enumerate(zip(base["reactions"], minus["reactions"], plus["reactions"], strict=True)):
        kind = "rate-constant" if "rate-constant" in a else "sticking-coefficient"
        values = [r.get(kind, {}).get("A") for r in (a, b, c)]
        if values[0] == values[1] == values[2]:
            continue
        if not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values):
            raise ValueError("positive_numeric_cantera_prefactors_required")
        original, low, high = values
        h = math.log(high / original)
        if step is None:
            step = h
        if not (0 < h < math.inf and math.isclose(h, step) and math.isclose(h, math.log(original / low))):
            raise ValueError("common_symmetric_cantera_log_step_required")
        changes.append(dict(reaction_index=i, equation=a["equation"], parameter=kind + ".A",
                            baseline=original, minus=low, plus=high))
        b[kind]["A"] = c[kind]["A"] = original
    if not changes or not (digest(base) == digest(minus) == digest(plus)):
        raise ValueError("cantera_prefactor_only_changes_required")
    return changes, step


def rate_sensitivity(data, read_mechanism):
    request = RateSensitivity.model_validate(data)
    samples = {k: _sample(getattr(request, k), request, read_mechanism) for k in ("baseline", "minus", "plus")}
    context = samples["baseline"][0]
    if any(row[0] != context for row in samples.values()):
        raise ValueError("cantera_sensitivity_condition_mismatch")
    changes, h = _changes(*(row[1] for row in samples.values()))
    evidence = {k: row[2] for k, row in samples.items()}
    result = dict(type="cantera_rate_sensitivity", scope="transient_group_response_not_steady_rate_control",
                  species=request.species, target=request.target, time_s=request.time_s, condition=context,
                  rate_units="kmol_m^-2_s^-1", sources=evidence, changes=changes, log_step=h,
                  formula="(ln(target_plus)-ln(target_minus))/(2*h)", solver_invocations=0)
    if any(row["target_rate"] <= row["resolution"] for row in evidence.values()):
        return dict(result, status="unavailable", reason="target_not_positive_above_resolution", sensitivity=None)
    delta = math.log(evidence["plus"]["target_rate"]) - math.log(evidence["minus"]["target_rate"])
    return dict(result, status="evaluated", sensitivity=delta / (2 * h))
