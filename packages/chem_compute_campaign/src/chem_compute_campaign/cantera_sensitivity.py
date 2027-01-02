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


class MissingTemperatures(Input):
    """Read-only, one prefactor group. List desired temperatures in priority order."""

    temperatures_k: list[float] = Field(min_length=1, description="Distinct positive targets from the scan.")
    available: list[SavedRun] = Field(default_factory=list, description="Other matching baseline or perturbed runs.")
    max_solves: int = Field(ge=0, description="Only propose whole missing sets fitting this budget. Never run them.")


class RateSensitivity(Input):
    """Compare a common exp(±h) scaling of one or more numeric A values at an exact recorded time."""

    baseline: SavedRun
    minus: SavedRun
    plus: SavedRun
    species: Name
    target: Literal["net_production", "net_consumption"]
    time_s: float = Field(gt=0)
    surface_intermediate: Name | None = Field(
        default=None, description="Optional exact surface name. Replay target gas flux, intermediate balance "
        "and coverage residual at the same recorded time for baseline and both perturbations.")
    plan: MissingTemperatures | None = None


def _sample(run, request, read_mechanism, *, with_flux=False):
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
    if with_flux and request.surface_intermediate is not None:
        from .cantera_flux import reaction_flux

        evidence["flux"] = reaction_flux(dict(
            prediction=raw, project_mechanism=project, temperature_k=record.temperature_k, time_s=request.time_s,
            species=request.species, surface_intermediate=request.surface_intermediate,
        ), read_mechanism=read_mechanism)
    return context, json.loads(model), evidence, raw["steady"]["tolerance_s_inv"] if request.plan else None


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


def _temperature_plan(request, samples, reader):
    from .cantera_kinetics import CanteraSurfaceInput

    plan = request.plan
    temperatures = plan.temperatures_k
    if min(temperatures) <= 0 or len(set(temperatures)) != len(temperatures):
        raise ValueError("distinct_positive_cantera_temperatures_required")
    context, _, _, tolerance = samples["baseline"]
    state = context["standard_state"]
    inputs = {key: getattr(request, key).project_mechanism for key in samples}
    by_temperature = {context["temperature_k"]: context}
    known = {(context["temperature_k"], key): item[2]["prediction_sha256"] for key, item in samples.items()}
    for run in plan.available:
        other, _, evidence, _ = _sample(run, request, reader)
        t = other["temperature_k"]
        role = next((k for k, m in inputs.items() if run.project_mechanism == m), None)
        if (role is None or not _same_experiment(context, other)
                or by_temperature.setdefault(t, other) != other):
            raise ValueError("cantera_plan_requires_matching_group_and_conditions")
        if known.setdefault((t, role), evidence["prediction_sha256"]) != evidence["prediction_sha256"]:
            raise ValueError("ambiguous_cantera_temperature_role")

    rows = []
    remaining = plan.max_solves
    for t in temperatures:
        reuse = {key: known[t, key] for key in samples if (t, key) in known}
        missing = [key for key in samples if key not in reuse]
        proposed = {}
        if len(missing) <= remaining:
            for key in missing:
                cfg = CanteraSurfaceInput(
                    mechanism=inputs[key], gas_phase=context["gas_phase"], surface_phase=context["surface_phase"],
                    temperature_k=t, pressure_pa=state["gas_pressure_pa"], gas_mole_fractions=state["gas_composition"],
                    surface_coverages=context["initial_coverages"], time_s=request.time_s,
                    steady_tolerance_s_inv=tolerance, expected_site_density_mol_cm2=state["site_density_mol_cm2"],
                    selectivity_products=[request.species],
                )
                proposed[key] = dict(cantera_surface=cfg.model_dump(mode="json"))
            remaining -= len(missing)
        rows.append(dict(temperature_k=t, reused_prediction_sha256=reuse, missing=missing, handoffs=proposed,
                         status="recorded" if not missing else "proposed" if proposed else "deferred"))
    return dict(rows=rows, proposed_solves=plan.max_solves - remaining, max_solves=plan.max_solves,
                scope="supplied_records_only_not_sensitivity_or_convergence", submitted=False)


def _same_experiment(base, other):
    # Re-normalizing saved fractions on TPX assignment can move them by a few ulps.
    # This tolerance is for plan inventory only, not the actual sensitivity comparison.
    left, right = base["standard_state"], other["standard_state"]
    for a, b in [(left["gas_composition"], right["gas_composition"]),
                 (base["initial_coverages"], other["initial_coverages"])]:
        if a.keys() != b.keys() or any(not math.isclose(a[k], b[k], rel_tol=2e-15) for k in a):
            return False
    return base == dict(other, temperature_k=base["temperature_k"], initial_coverages=base["initial_coverages"],
                        standard_state=dict(right, gas_composition=left["gas_composition"]))


def rate_sensitivity(data, read_mechanism):
    request = RateSensitivity.model_validate(data)
    samples = {k: _sample(getattr(request, k), request, read_mechanism, with_flux=True)
               for k in ("baseline", "minus", "plus")}
    context = samples["baseline"][0]
    if any(row[0] != context for row in samples.values()):
        raise ValueError("cantera_sensitivity_condition_mismatch")
    changes, h = _changes(*(row[1] for row in samples.values()))
    evidence = {k: row[2] for k, row in samples.items()}
    result = dict(type="cantera_rate_sensitivity", scope="transient_group_response_not_steady_rate_control",
                  species=request.species, target=request.target, time_s=request.time_s, condition=context,
                  rate_units="kmol_m^-2_s^-1", sources=evidence, changes=changes, log_step=h,
                  formula="(ln(target_plus)-ln(target_minus))/(2*h)", solver_invocations=0)
    if request.plan:
        result["temperature_plan"] = _temperature_plan(request, samples, read_mechanism)
    if any(row["target_rate"] <= row["resolution"] for row in evidence.values()):
        return dict(result, status="unavailable", reason="target_not_positive_above_resolution", sensitivity=None)
    delta = math.log(evidence["plus"]["target_rate"]) - math.log(evidence["minus"]["target_rate"])
    return dict(result, status="evaluated", sensitivity=delta / (2 * h))
