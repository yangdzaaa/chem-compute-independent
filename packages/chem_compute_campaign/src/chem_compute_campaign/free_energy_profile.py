"""CHE profiles and supported metal comparisons from signed state energies."""

from __future__ import annotations

import math
from fractions import Fraction
from sys import float_info
from typing import Annotated, Any, Literal

from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    electrochemical_reservoir_corrections,
)
from chem_compute_core.reaction_bookkeeping import (
    ReactionBookkeepingSpec,
    ReactionReservoir,
    ReactionSpecies,
    evaluate_reaction_bookkeeping,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .free_energy_checks import check_energy_context, check_trajectory


class _ProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class SiteComparison(_ProfileInput):
    support_id: str = Field(pattern=r"\S")
    support_formula: str = Field(pattern=r"\S")
    monomers: dict[str, str] = Field(min_length=1)
    energy_kind: Literal["electronic", "gibbs"]


def site_comparison(baseline: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Compare n M/S with Mn/S + (n-1) S. No gas/bulk convention is inferred."""
    from ase.formula import Formula

    config = SiteComparison.model_validate(profile)
    rows, _ = _profile_rows(baseline, pathway_reference=None)
    by_id = {row["state_id"]: row for row in rows}
    info: dict[str, tuple[str, int, str]] = {}
    for row in rows:
        name = row["state_id"]
        if row.get("support_id") != config.support_id:
            raise ValueError(f"site_support_mismatch:{name}")
        if config.energy_kind == "electronic" and row["delta_frequency_ev"] != 0:
            raise ValueError(f"electronic_comparison_contains_thermal_term:{name}")
        if not row.get("net_formula"):
            raise ValueError(f"site_metal_formula_required:{name}")
        counts = Formula(row["net_formula"], strict=True).count()
        refs = row["reference_stoichiometry"]
        if len(counts) != 1 or len(refs) != 1:
            raise ValueError(f"single_element_site_series_required:{name}")
        metal, size = next(iter(counts.items()))
        reference, coefficient = next(iter(refs.items()))
        if metal not in config.monomers or size < 1 or coefficient != -size:
            raise ValueError(f"site_reference_per_atom_required:{name}")
        info[name] = metal, size, reference
    for metal, monomer in config.monomers.items():
        if monomer not in info or info[monomer][:2] != (metal, 1):
            raise ValueError(f"site_monomer_mismatch:{metal}")
        if not any(element == metal and n > 1 for element, n, _ in info.values()):
            raise ValueError(f"site_cluster_required:{metal}")
    comparisons = []
    for name, (metal, size, reference) in info.items():
        state = by_id[name]
        monomer = config.monomers[metal]
        single = by_id[monomer]
        check_energy_context((single, state))
        if info[monomer][2] != reference or not math.isclose(
            state["delta_reference_ev"] / size, single["delta_reference_ev"], rel_tol=0, abs_tol=1e-8
        ):
            raise ValueError(f"site_reservoir_mismatch:{name}")
        total = state["delta_g_ev"]
        difference = total - size * single["delta_g_ev"]
        if not math.isfinite(difference):
            raise ValueError(f"site_comparison_nonfinite:{name}")
        comparisons.append({
            "metal": metal, "size": size, "state_id": name, "monomer_id": monomer,
            "reference": reference, "formation_ev": total, "formation_per_atom_ev": total / size,
            "aggregation_ev": difference if size > 1 else None,
            "relative_to_monomer_per_atom_ev": difference / size,
        })
    return {**config.model_dump(), "rows": comparisons, "kinetics_evaluated": False,
            "aggregation_reaction": "n M/S -> Mn/S + (n-1) S"}


class Reservoir(_ProfileInput):
    potential_v: float
    scale: Literal["SHE", "RHE"]
    ph: float


class Consumption(_ProfileInput):
    """Cumulative counts from the common origin, never incremental step counts."""

    electrons: Annotated[int, Field(ge=0)]
    protons: Annotated[int, Field(ge=0)]


_Name = Annotated[str, Field(min_length=1, pattern=r"^\S(?:.*\S)?$")]


class ReactionStep(_ProfileInput):
    step_id: _Name
    stoichiometry: dict[_Name, float] = Field(
        min_length=2, max_length=24,
        description="Signed state coefficients, products positive. H+ and e- follow from cumulative counts.",
    )

    @model_validator(mode="after")
    def directed(self) -> ReactionStep:
        values = self.stoichiometry.values()
        if 0 in values or not min(values) < 0 < max(values):
            raise ValueError("che_step_requires_nonzero_reactants_and_products")
        return self


class ReactionPath(_ProfileInput):
    path_id: _Name
    steps: list[ReactionStep] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def connected(self) -> ReactionPath:
        if len({s.step_id for s in self.steps}) != len(self.steps):
            raise ValueError("che_duplicate_step_id")
        for left, right in zip(self.steps, self.steps[1:], strict=False):
            if not any(n > 0 and right.stoichiometry.get(k, 0) < 0
                       for k, n in left.stoichiometry.items()):
                raise ValueError("che_steps_require_shared_intermediate")
        return self


class CHEProfile(_ProfileInput):
    basis: Literal["cumulative_from_common_reference"]
    reference: Reservoir
    reference_ref: str = Field(min_length=1, max_length=256, pattern=r"\S")
    conditions: list[Reservoir] = Field(min_length=1, max_length=6)
    counts: dict[str, Consumption] = Field(min_length=2, max_length=24)
    pathways: list[ReactionPath] = Field(
        default_factory=list, max_length=16,
        description="Optional ordered paths. Supply net_formula, charge, sites, reference_state, "
        "converged and imaginary_modes for each state. Thermodynamics only, no selectivity.",
    )


def state_issue(state: dict[str, Any], *, pathway_reference: str | None) -> str | None:
    """An explicit failure cannot be rescued by a finite energy."""
    from .periodic_handoff import check_energy_flags

    try:
        check_energy_flags(state)
    except ValueError as exc:
        return str(exc)
    if pathway_reference is not None:
        if state.get("reference_state") != pathway_reference:
            return "che_reference_state_mismatch"
        if state.get("delta_static_ev") is None:
            return "missing_static_energy"
        if state.get("delta_reference_ev") is None:
            return "missing_reference_correction"
        if state.get("delta_frequency_ev") is None:
            return "missing_frequency_correction"
        if state.get("converged") is not True:
            return "convergence_unknown"
        if type(state.get("imaginary_modes")) is not int or state["imaginary_modes"] != 0:
            return "minimum_not_verified"
    return None


def _check_profile_components(row: dict[str, Any], baseline: dict[str, Any]) -> None:
    if (baseline.get("unit", "eV") != "eV" or row.get("unit", "eV") != "eV"
            or any(k in row and k in baseline and row[k] != baseline[k]
                   for k in ("method_profile", "temperature_k"))):
        raise ValueError("free_energy_comparability_or_unit_mismatch")
    terms = ("delta_static_ev", "delta_frequency_ev", "delta_reference_ev")
    total = row.get("delta_g_ev")
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not math.isfinite(total):
        raise ValueError("free_energy_evidence_mismatch")
    if any(k in row for k in terms) and (
        any(type(row.get(k)) not in (int, float) for k in terms)
        or not math.isclose(math.fsum(row[k] for k in terms), total, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("free_energy_evidence_mismatch")


def _profile_rows(
    baseline: dict[str, Any], *, pathway_reference: str | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Validate previously produced rows before a plotted level can reuse them."""
    from .periodic_handoff import check_energy_flags, check_static_sources

    unavailable = dict(baseline.get("unavailable_states", {}))
    if pathway_reference is not None and baseline.get("status") == "partial" and unavailable:
        # The aggregate status describes omitted candidates, not the surviving rows.
        check_energy_flags({k: v for k, v in baseline.items() if k != "status"})
    else:
        check_energy_flags(baseline)
    rows = []
    seen = set()
    checks = baseline.get("state_checks", {})
    if not isinstance(checks, dict):
        raise ValueError("free_energy_evidence_mismatch")
    for row in baseline["rows"]:
        name = row["state_id"]
        if name in seen or name in unavailable:
            raise ValueError(f"conflicting_free_energy_state:{name}")
        seen.add(name)
        issue = state_issue(row, pathway_reference=pathway_reference)
        if not issue:
            try:
                if name in checks:
                    record = checks[name]
                    check_energy_flags(record)
                    if (record.get("identity", "not_evaluated") not in ("graph_preserved", "not_evaluated")
                            or record.get("element_balance", "not_evaluated") not in ("balanced", "not_evaluated")):
                        raise ValueError("free_energy_evidence_mismatch")
                if "trajectory" in row:
                    check_trajectory(row["trajectory"], name)
                if "static_sources" in row:
                    check_static_sources(row)
                _check_profile_components(row, baseline)
            except (ValueError, ArithmeticError) as exc:
                issue = str(exc)
        if not issue:
            rows.append(row)
        elif pathway_reference is None:
            raise ValueError(f"{issue}:{name}")
        else:
            unavailable[name] = issue
    if not rows:
        raise ValueError("no_usable_free_energy_states")
    return rows, unavailable


def _carrier(role: str, consumed: float, reference: str) -> ReactionReservoir:
    electron = role == "electron"
    return ReactionReservoir(
        role="electron" if electron else "proton", coefficient=-consumed,
        species=ReactionSpecies(
            species_ref=f"CHE/{role}", element_counts={} if electron else {"H": 1.0},
            charge_e=-1 if electron else 1, identity_ref=role, composition_source_ref=reference,
        ),
        # The input levels already contain the reference terms exactly once.
        chemical_potential_ev=0.0, chemical_potential_source_ref=reference,
        reference_state_ref=reference,
    )


def _net_consumption(terms: list[Fraction]) -> float:
    """Suppress cancellation at input precision, not a small reaction extent."""
    total = sum(terms, Fraction(0))
    magnitude = sum(map(abs, terms), Fraction(0))
    if abs(total) <= Fraction.from_float(float_info.epsilon) * magnitude:
        return 0.0
    return float(total)


def _step_evidence(
    step: ReactionStep, rows: dict[str, dict[str, Any]], config: CHEProfile,
    unavailable: dict[str, str], method: str,
) -> dict[str, Any]:
    from ase.formula import Formula

    terms = step.stoichiometry
    result = step.model_dump()
    issues = {k: unavailable.get(k, "missing_state") for k in terms if k not in rows}
    if issues:
        return dict(result, status="unresolved", state_issues=issues)
    try:
        check_energy_context(rows[key] for key in terms)
    except ValueError as exc:
        return dict(result, status="unresolved", blockers=[str(exc)])
    species = []
    sites: dict[str, Fraction] = {}
    electron_terms, proton_terms = [], []
    for name, coefficient in terms.items():
        state = rows[name]
        pools = state.get("sites")
        if (not isinstance(pools, dict) or any(
            not k.strip() or k != k.strip() or type(n) is not int or n <= 0 for k, n in pools.items()
        ) or type(state.get("charge")) is not int or not state.get("net_formula")):
            issues[name] = "che_composition_charge_or_sites_missing"
            continue
        factor = Fraction(str(coefficient))
        for pool, count in pools.items():
            sites[pool] = sites.get(pool, Fraction(0)) + count * factor
        electron_terms.append(factor * config.counts[name].electrons)
        proton_terms.append(factor * config.counts[name].protons)
        composition = Formula(state["net_formula"], strict=True).count()
        species.append(ReactionSpecies(
            species_ref=name, element_counts={element: float(n) for element, n in composition.items()},
            charge_e=state["charge"], identity_ref=name, composition_source_ref=state["evidence"][0],
        ))
    if issues:
        return dict(result, status="unresolved", state_issues=issues)
    electrons = _net_consumption(electron_terms)
    protons = _net_consumption(proton_terms)
    carriers = tuple(_carrier(role, amount, config.reference_ref)
                     for role, amount in (("electron", electrons), ("proton", protons)) if amount)
    # Scale down the absolute tolerance too, so tiny coefficients cannot evade balance.
    tolerance = 1e-12 * min(1.0, max(map(abs, terms.values())))
    checked = evaluate_reaction_bookkeeping(
        ReactionBookkeepingSpec(method_profile_ref=method, balance_tolerance=tolerance,
                                state_species=tuple(species), reservoirs=carriers),
        stoichiometry=terms,
    )
    blockers = list(checked.gate.blockers)
    if any(abs(v) > tolerance for v in sites.values()):
        blockers.append("reaction_site_imbalance")
    return dict(result, status="unresolved" if blockers else "balanced", blockers=blockers,
                electrons_consumed=electrons, protons_consumed=protons,
                charge_residual_e=checked.charge_residual_e, element_residuals=checked.element_residuals,
                site_residuals={k: float(v) for k, v in sites.items()})


def _path_at_condition(
    name: str, steps: list[dict[str, Any]], levels: dict[str, float], target: Reservoir,
) -> dict[str, Any]:
    # Fixed pH: each step imposes dG(U) + n_e * (U' - U) <= 0.
    evaluated: list[dict[str, Any]] = []
    upper: dict[str, float] = {}
    lower: dict[str, float] = {}
    uphill: list[str] = []
    complete = True
    for step in steps:
        if step["status"] != "balanced":
            complete = False
            evaluated.append(step)
            continue
        terms = step["stoichiometry"]
        delta = math.fsum(n * levels[k] for k, n in terms.items())
        electrons = step["electrons_consumed"]
        key = step["step_id"]
        if not math.isfinite(delta):
            raise ValueError("che_nonfinite_step")
        if electrons:
            bound = target.potential_v - delta / electrons
            if not math.isfinite(bound):
                raise ValueError("che_nonfinite_limit")
            (upper if electrons > 0 else lower)[key] = bound
        elif delta > 1e-12 * max(map(abs, terms.values())):
            uphill.append(key)
        evaluated.append(dict(step, delta_g_ev=delta))
    lo = max(lower.values(), default=None)
    hi = min(upper.values(), default=None)
    impossible = bool(uphill) or (lo is not None and hi is not None and lo > hi + 1e-12)
    output: dict[str, Any] = dict(path_id=name, steps=evaluated, potential_independent_uphill=uphill,
                                  limiting_potential_v=None, limiting_steps=[])
    if not complete:
        return dict(output, status="unresolved")
    output["net_delta_g_ev"] = math.fsum(step["delta_g_ev"] for step in evaluated)
    output["net_stoichiometry"] = {
        key: value for key in levels
        if (value := math.fsum(s["stoichiometry"].get(key, 0) for s in evaluated))
    }
    if impossible:
        return dict(output, status="no_feasible_potential")
    if lo is not None and hi is not None and lo > hi:
        lo = hi = hi + (lo - hi) / 2  # The same bound to within 1e-12 V.
    output["potential_interval_v"] = [lo, hi]
    if bool(upper) != bool(lower):
        limit = hi if upper else lo
        assert limit is not None
        output.update(limiting_potential_v=limit, bound="upper" if upper else "lower",
                      limiting_steps=[k for k, v in (upper or lower).items()
                                      if math.isclose(v, limit, abs_tol=1e-12, rel_tol=0)])
    return dict(output, status="resolved")


def che_profile(baseline: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Shift each declared state once. Connecting lines would imply unsupported barriers."""
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPage,
        PlotPoint,
        PlotSource,
        PlotStyle,
        ScientificPlot,
    )

    config = CHEProfile.model_validate(profile)
    if len(set(config.conditions)) != len(config.conditions):
        raise ValueError("che_duplicate_condition")
    rows, unavailable = _profile_rows(baseline, pathway_reference=config.reference_ref if config.pathways else None)
    supplied = {row["state_id"] for row in rows}
    declared = {key for path in config.pathways for step in path.steps for key in step.stoichiometry}
    # Only named path participants can be missing on one side of the join.
    unmatched = (supplied | unavailable.keys()) ^ config.counts.keys()
    if len(supplied) != len(rows) or unmatched - declared:
        raise ValueError("che_counts_must_match_states")
    unshifted = supplied - config.counts.keys()
    if unshifted:
        unavailable.update(dict.fromkeys(unshifted, "che_counts_missing"))
        rows = [row for row in rows if row["state_id"] not in unshifted]
        if not rows:
            raise ValueError("che_counts_must_match_states")
    # Named pathways check each step independently below. A plain diagram
    # puts all levels on one axis and has no smaller comparison group.
    if not config.pathways:
        check_energy_context(rows)
    labels = [row["state_id"] for row in rows]
    if len({p.path_id for p in config.pathways}) != len(config.pathways):
        raise ValueError("che_duplicate_path_id")
    lookup = dict(zip(labels, rows, strict=True))
    try:
        paths = {
            path.path_id: [
                _step_evidence(step, lookup, config, unavailable, baseline["method_profile"])
                for step in path.steps
            ] for path in config.pathways
        }
    except ArithmeticError as exc:
        raise ValueError("che_nonfinite_step") from exc
    temperature = baseline["temperature_k"]
    reference = config.reference
    series = []
    datasets = []
    for index, target in enumerate(config.conditions):
        convention = ElectrochemicalReservoirConvention(
            potential_scale=target.scale, potential_reference_scale=reference.scale,
        )
        points = []
        energies = []
        shifts = []
        sources = {}
        for x, row in enumerate(rows):
            name = row["state_id"]
            consumed = config.counts[name]
            try:
                electron, proton = electrochemical_reservoir_corrections(
                    convention=convention, electrons_consumed=consumed.electrons,
                    protons_consumed=consumed.protons, potential_v=target.potential_v,
                    potential_reference_v=reference.potential_v, ph=target.ph,
                    ph_reference=reference.ph, temperature_k=temperature,
                )
                energy = math.fsum((row["delta_g_ev"], electron, proton))
            except OverflowError as exc:
                raise ValueError("che_nonfinite_shift") from exc
            shifts.append({"state_id": name, "electron_ev": electron, "proton_ev": proton})
            energies.append(energy)
            if x:
                points.append(PlotPoint(x=x - 0.5, y=None))
            # Equal energies (especially the common origin) must not hide a condition.
            spacing = 0.8 / len(config.conditions)
            center = x + (index - (len(config.conditions) - 1) / 2) * spacing
            points.extend([
                PlotPoint(x=center - 0.4 * spacing, y=energy, point_id=name),
                PlotPoint(x=center + 0.4 * spacing, y=energy),
            ])
            sources[name] = {
                "evidence": row["evidence"], "baseline_ev": row["delta_g_ev"],
                "counts": consumed.model_dump(), "reference": reference.model_dump(),
                "condition": target.model_dump(), "temperature_k": temperature,
            }
        series.append({"condition": target.model_dump(), "energies_ev": energies, "shifts": shifts})
        if paths:
            levels = dict(zip(labels, energies, strict=True))
            try:
                series[-1]["pathways"] = [
                    _path_at_condition(name, steps, levels, target) for name, steps in paths.items()
                ]
            except ArithmeticError as exc:
                raise ValueError("che_nonfinite_step") from exc
        datasets.append(PlotDataset(
            dataset_id=f"che-{index + 1}", points=points, y_unit="eV",
            label=f"{target.potential_v:g} V vs {target.scale}, pH {target.ph:g}",
            source=PlotSource(
                point_sources=sources, source_ref={"reference": config.reference_ref,
                    "method_profile": baseline["method_profile"]},
                data_note="Fixed-charge CHE levels relative to one reference. No transition barriers.",
            ),
        ))
    indexed = len(labels) > 10 or any(len(s) > 12 for s in labels)
    ticks = {float(i): str(i + 1) if indexed else s for i, s in enumerate(labels)}
    wide = len(labels) > 5 or sum(map(len, labels)) > 25 or len(datasets) > 2
    document = ScientificPlot(
        figure_id="che-free-energy", title=f"CHE free energy at {temperature:g} K",
        x_axis=PlotAxis(label="State index" if indexed else "Reaction state", tick_labels=ticks, minor_ticks=0),
        y_axis=PlotAxis(label="Relative free energy", unit="eV"),
        style=PlotStyle(page=PlotPage(width_mm=522.31) if wide else PlotPage()),
        datasets=datasets,
    )
    return {
        "basis": config.basis, "reference": reference.model_dump(), "reference_ref": config.reference_ref,
        **({"kinetics_evaluated": False, "selectivity_evaluated": False,
            "pathway_model": "fixed_charge_che.v1"} if paths else {}),
        **({"unshifted_states": sorted(unshifted)} if unshifted else {}),
        "state_order": labels, "series": series, "unit": "eV", "temperature_k": temperature,
        "document": document.model_dump(mode="json"),
        "figure_identity": document.identity(),
    }
