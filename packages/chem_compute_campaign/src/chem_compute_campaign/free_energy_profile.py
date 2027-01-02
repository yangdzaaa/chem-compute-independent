"""CHE profiles and supported metal comparisons from signed state energies."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from sys import float_info
from typing import Annotated, Any, Literal

from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    electrochemical_reservoir_corrections,
)
from chem_compute_core.energy_evidence import (
    energy_evidence_issue,
    energy_source_layers,
    same_evidence_value,
)
from chem_compute_core.reaction_bookkeeping import (
    ReactionBookkeepingSpec,
    ReactionReservoir,
    ReactionSpecies,
    evaluate_reaction_bookkeeping,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .free_energy_checks import (
    check_elements,
    check_energy_context,
    check_static_series,
    check_trajectory,
    formula_counts,
    reaction_identity_issue,
    signed_energy_kind,
    support_composition,
    support_ratio,
)
from .free_energy_coverage import CoverageSeries, coverage_table
from .free_energy_response import PotentialComparison, compare_potentials


class _ProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class SiteComparison(_ProfileInput):
    support_id: str = Field(pattern=r"\S")
    support_formula: str = Field(
        pattern=r"\S",
        description="Bare support formula with positive counts or flat decimal site occupancies. "
        "Match explicit support formulas "
        "by reduced composition. A formula alone does not establish the same slab or energy.",
    )
    monomers: dict[str, str] = Field(min_length=1)
    energy_kind: Literal["electronic", "gibbs"] = Field(
        description="Electronic requires zero frequency corrections. Explicit zeros are allowed for "
        "Gibbs but do not demonstrate a thermal calculation.",
    )

    @model_validator(mode="after")
    def valid_support(self) -> SiteComparison:
        support_ratio(self.support_formula)
        return self


def _site_sources(rows: list[dict[str, Any]], config: SiteComparison) -> dict[str, Any]:
    """Check cancellation of the common support and each named metal reservoir."""
    expected = support_ratio(config.support_formula)
    matched: list[str] = []
    unconfirmed: list[str] = []
    contexts: dict[tuple[str, str], str] = {}
    for row in rows:
        name = row["state_id"]
        ratio = support_composition(row)
        if ratio is not None and ratio != expected:
            raise ValueError(f"site_support_formula_mismatch:{name}")
        (matched if ratio is not None else unconfirmed).append(name)
        for layer in energy_source_layers(row):
            for field in ("system_ref", "reference_state"):
                if field in layer:
                    value = layer[field]
                    reference = next(iter(row["reference_stoichiometry"])) if field == "reference_state" else ""
                    if (not isinstance(value, str) or not value.strip()
                            or contexts.setdefault((field, reference), value) != value):
                        raise ValueError(f"reaction_reference_mismatch:{field}")
        if signed_energy_kind(row) not in (None, config.energy_kind):
            raise ValueError(f"site_energy_kind_mismatch:{name}")
    return {
        "support_ratio": expected,
        "formula_matched_states": matched,
        "formula_unconfirmed_states": unconfirmed,
        "static_source_states": [r["state_id"] for r in rows if "static_sources" in r],
        "common_support_frame": check_static_series(rows),
        "zero_frequency_correction_states": [r["state_id"] for r in rows if r["delta_frequency_ev"] == 0],
        "thermal_calculation_verified": False,
        "scope": "conditional_on_common_bare_support_and_per_atom_reservoir",
    }


def site_comparison(baseline: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Compare n M/S with Mn/S + (n-1) S. No gas/bulk convention is inferred."""
    config = SiteComparison.model_validate(profile)
    rows, _ = _profile_rows(baseline, pathway_reference=None)
    by_id = {row["state_id"]: row for row in rows}
    info: dict[str, tuple[str, int, str]] = {}
    for row in rows:
        name = row["state_id"]
        if row.get("support_id") != config.support_id:
            raise ValueError(f"site_support_mismatch:{name}")
        if "delta_frequency_ev" not in row:
            raise ValueError(f"missing_frequency_correction:{name}")
        if config.energy_kind == "electronic" and (row["delta_frequency_ev"] != 0 or row.get("reference_corrections")):
            raise ValueError(f"electronic_comparison_contains_thermal_term:{name}")
        if not row.get("net_formula"):
            raise ValueError(f"site_metal_formula_required:{name}")
        counts = formula_counts(row["net_formula"], f"target_formula_invalid:{name}")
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
    # Different metals can use different bulk reservoirs. Check each series
    # as a whole even when a monomer lacks labels present on two clusters.
    for metal in config.monomers:
        check_energy_context((r for r in rows if info[r["state_id"]][0] == metal), require_gibbs=False)
    evidence = _site_sources(rows, config)
    comparisons = []
    for name, (metal, size, reference) in info.items():
        state = by_id[name]
        monomer = config.monomers[metal]
        single = by_id[monomer]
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
    return {**config.model_dump(), "rows": comparisons, "evidence": evidence, "kinetics_evaluated": False,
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


class SupportZero(_ProfileInput):
    """One whole bare cell, not an isolated atom, gas reservoir or a fitted free energy."""

    state_id: _Name
    from_state: _Name
    sites: dict[_Name, Annotated[int, Field(gt=0)]] = Field(min_length=1)
    charge: int


class CHEProfile(_ProfileInput):
    basis: Literal["cumulative_from_common_reference"]
    reference: Reservoir
    reference_ref: str = Field(min_length=1, max_length=256, pattern=r"\S")
    conditions: list[Reservoir] = Field(min_length=1, max_length=6)
    counts: dict[str, Consumption] = Field(
        min_length=1, max_length=24, description="At least two states except for a single coverage average.",
    )
    coverage_series: CoverageSeries | None = Field(
        default=None, description="Report cell totals, per-adsorbate means and adjacent increments "
        "for named configurations on the same verified cell. Never assume a missing predecessor.",
    )
    support_zero: SupportZero | None = Field(
        default=None, description="Optional bare cell from a named, checked static adsorption row. "
        "Use a distinct state_id in the path and counts with zero protons/electrons. "
        "Declare charge and sites per whole cell. No absolute support free energy is inferred.",
    )
    potential_comparison: PotentialComparison | None = Field(
        default=None, description="Compare declared CHE paths as written over a fixed-pH voltage window. "
        "Optional plot of net or largest step reaction energies, not activation barriers.",
    )
    plot_path_id: _Name | None = Field(
        default=None, description="Draw this declared path relative to its initial mixture, including the "
        "reference and requested conditions. Unresolved paths have no figure. Omit for individual state levels.",
    )
    pathways: list[ReactionPath] = Field(
        default_factory=list, max_length=16,
        description="Optional ordered paths. Supply net_formula, charge, sites, reference_state, "
        "converged and imaginary_modes for each state. Balanced steps report reference_delta_g_ev, "
        "electron_shift_ev and proton_shift_ev. Only sum steps with compatible path references. "
        "Thermodynamics only, no selectivity.",
    )

    @model_validator(mode="after")
    def sufficient_states(self) -> CHEProfile:
        if len(self.counts) < 2 and not self.coverage_series:
            raise ValueError("che_profile_requires_two_states")
        return self


def reference_impacts(states: list[dict[str, Any]], profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Reconcile copies of a selected static reference before dropping failed states."""
    from .periodic_handoff import _outcar_digest

    users: dict[tuple[str, str | None], dict[str, None]] = {}
    failures: dict[tuple[str, str | None], str] = {}
    for state in states:
        sources = state.get("static_sources")
        if not isinstance(sources, dict):
            continue
        refs = sources.get("references")
        for point in [sources.get("support"), *(refs.values() if isinstance(refs, dict) else ())]:
            if not isinstance(point, dict):
                continue
            digest, frame = point.get("artifact_sha256"), point.get("frame_id")
            if not _outcar_digest(digest) or (frame is not None and not isinstance(frame, str)):
                continue
            key = (digest, frame)
            users.setdefault(key, {})[state["state_id"]] = None
            # State-specific formula, thermal and method checks stay local.
            # Only the selected source, not its retry history, can veto copies.
            issue = reaction_identity_issue(point) or energy_evidence_issue(point)
            if issue in {
                "reference_acceptance_withdrawn", "reference_not_current",
                "reference_integrity_failed", "reference_not_accepted",
                "electronic_not_converged", "incomplete_static_output",
            }:
                failures.setdefault(key, issue)

    if not failures:
        return []
    config = CHEProfile.model_validate(profile)
    impacts = []
    for key, issue in failures.items():
        used = users[key]
        affected = set(used)
        if config.support_zero and config.support_zero.from_state in used:
            affected.add(config.support_zero.state_id)
        impacts.append(dict(
            artifact_sha256=key[0], frame_id=key[1], issue=issue, states=list(used),
            affected_steps=[
                dict(path_id=path.path_id, step_id=step.step_id)
                for path in config.pathways for step in path.steps
                if not affected.isdisjoint(step.stoichiometry)
            ],
        ))
    return impacts


def state_issue(state: dict[str, Any], *, pathway_reference: str | None) -> str | None:
    """An explicit failure cannot be rescued by a finite energy."""
    from .periodic_handoff import check_energy_flags

    try:
        check_energy_flags(state)
    except ValueError as exc:
        # The caller adds the state label when reporting the issue.
        return str(exc).removesuffix(f":{state['state_id']}") if state.get("state_id") else str(exc)
    if pathway_reference is not None:
        if state.get("reference_state") != pathway_reference:
            return "che_reference_state_mismatch"
        if state.get("delta_static_ev") is None:
            return "missing_static_energy"
        if signed_energy_kind(state) == "electronic":
            return "free_energy_requires_gibbs_basis"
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
    from .periodic_handoff import _finite_number

    if (baseline.get("unit", "eV") != "eV" or row.get("unit", "eV") != "eV"
            or ("temperature_k" in row and not _finite_number(row["temperature_k"]))
            or any(k in row and k in baseline and row[k] != baseline[k]
                   for k in ("method_profile", "temperature_k"))):
        raise ValueError("free_energy_comparability_or_unit_mismatch")
    terms = ("delta_static_ev", "delta_frequency_ev", "delta_reference_ev")
    total = row.get("delta_g_ev")
    if not _finite_number(total):
        raise ValueError("free_energy_evidence_mismatch")
    if any(k in row for k in terms) and (
        any(not _finite_number(row.get(k)) for k in terms)
        or not math.isclose(math.fsum(row[k] for k in terms), total, rel_tol=0, abs_tol=1e-9)
    ):
        raise ValueError("free_energy_evidence_mismatch")
    evidence = row.get("evidence")
    if (not isinstance(evidence, list) or not evidence
            or any(not isinstance(item, str) or not item.strip() for item in evidence)):
        raise ValueError("free_energy_reference_and_evidence_required")
    if "net_formula" in row:
        check_elements(row["state_id"], row["net_formula"], row.get("reference_formulas", {}),
                       row.get("reference_stoichiometry"), replay=True)


def _profile_rows(
    baseline: dict[str, Any], *, pathway_reference: str | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Validate previously produced rows before a plotted level can reuse them."""
    from .periodic_handoff import _finite_number, check_energy_flags, check_static_sources

    if (not _finite_number(baseline.get("temperature_k")) or baseline["temperature_k"] <= 0
            or not isinstance(baseline.get("method_profile"), str) or not baseline["method_profile"].strip()
            or not isinstance(baseline.get("rows"), list)):
        raise ValueError("free_energy_context_required")

    omitted = baseline.get("unavailable_states", {})
    if not isinstance(omitted, dict) or any(
        not isinstance(item, str) or not item.strip() for pair in omitted.items() for item in pair
    ):
        raise ValueError("free_energy_evidence_mismatch")
    unavailable = dict(omitted)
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
        if not isinstance(row, dict) or not isinstance(row.get("state_id"), str) or not row["state_id"].strip():
            raise ValueError("free_energy_evidence_mismatch")
        name = row["state_id"]
        if name in seen or name in unavailable:
            raise ValueError(f"conflicting_free_energy_state:{name}")
        seen.add(name)
        issue = state_issue(row, pathway_reference=pathway_reference)
        if not issue:
            try:
                if name in checks:
                    record = checks[name]
                    if not isinstance(record, dict):
                        raise ValueError("free_energy_evidence_mismatch")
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
            raise ValueError(issue if issue.endswith(f":{name}") else f"{issue}:{name}")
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


def _bind_support_zero(
    config: CHEProfile, rows: list[dict[str, Any]], unavailable: dict[str, str], declared: set[str],
) -> dict[str, Any] | None:
    """Cancel a checked support against itself only inside this profile."""
    spec = config.support_zero
    if not spec:
        return None
    name = spec.state_id
    counts = config.counts.get(name)
    if (name not in declared or name in unavailable or any(r["state_id"] == name for r in rows)
            or not counts or counts.protons or counts.electrons):
        raise ValueError("che_support_zero_requires_distinct_path_state_and_zero_counts")
    source = next((r for r in rows if r["state_id"] == spec.from_state), None)
    support = (source or {}).get("static_sources", {}).get("support")
    if (not source or not support or not all(support.get(k) for k in (
        "formula", "artifact_sha256", "geometry_hash", "origin", "method_version", "energy_reference",
    ))):
        unavailable[name] = "che_support_zero_requires_verified_bare_cell"
        return None
    for layer in energy_source_layers(support):
        for key, value in (("charge", spec.charge), ("sites", spec.sites),
                           ("reference_state", config.reference_ref)):
            if key in layer and not same_evidence_value(layer[key], value):
                unavailable[name] = "che_support_zero_mismatch:" + key
                return None
    identity = dict(**spec.model_dump(), basis="identical_bare_support_cancellation", support=support)
    # Profile-only origin. No claimed vibrational spectrum, absolute G or new
    # signed receipt which could be mistaken for an independent DFT result.
    rows.insert(0, dict(
        state_id=name, net_formula=support["formula"], sites=spec.sites, charge=spec.charge,
        reference_state=config.reference_ref, evidence=[support["artifact_sha256"]],
        delta_g_ev=0.0, support_zero=identity,
        **{k: source[k] for k in ("system_ref", "support_id", "method_profile", "method_version",
                                  "energy_reference", "temperature_k") if k in source},
    ))
    return identity


def _step_evidence(
    step: ReactionStep, rows: dict[str, dict[str, Any]], config: CHEProfile,
    unavailable: dict[str, str], method: str, support_zero: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from ase.formula import Formula

    terms = step.stoichiometry
    result = step.model_dump()
    issues = {k: unavailable.get(k, "missing_state") for k in terms if k not in rows}
    if issues:
        return dict(result, status="unresolved", state_issues=issues)
    try:
        from .free_energy_archive import check_che_interfaces

        check_energy_context(rows[key] for key in terms)
        # A bare reference without an interface declaration cannot vouch for
        # two incompatible adsorbate calculations. Compare this step only.
        check_che_interfaces(
            rows[key]["static_sources"][role]
            for key in terms if "static_sources" in rows[key]
            for role in ("adsorbed", "support")
        )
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
        if support_zero and name != support_zero["state_id"] and (pools or state.get("static_sources")):
            # Restore the subtracted slab for elemental accounting only.
            # Gas molecules have no sites and receive no slab.
            static = state.get("static_sources", {})
            support = support_zero["support"]
            if not pools or not same_evidence_value(static.get("support"), support):
                issues[name] = "che_support_zero_requires_identical_bare_cell"
                continue
            expected = Counter(Formula(support["formula"], strict=True).count())
            expected.update(composition)
            if expected != formula_counts(static["adsorbed"].get("formula"), "che_missing_surface_composition"):
                issues[name] = "che_surface_cell_composition_mismatch"
                continue
            composition = dict(expected)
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
    if not blockers:
        result["reference_delta_g_ev"] = math.fsum(n * rows[k]["delta_g_ev"] for k, n in terms.items())
    return dict(result, status="unresolved" if blockers else "balanced", blockers=blockers,
                electrons_consumed=electrons, protons_consumed=protons,
                charge_residual_e=checked.charge_residual_e, element_residuals=checked.element_residuals,
                site_residuals={k: float(v) for k, v in sites.items()})


def _path_reference_issue(steps: list[dict[str, Any]], rows: dict[str, dict[str, Any]]) -> str | None:
    # A partially documented intermediate can match either neighbour even
    # when the endpoints explicitly disagree. Check the union once per path.
    if len(steps) > 1 and all(step["status"] == "balanced" for step in steps):
        participants = dict.fromkeys(name for step in steps for name in step["stoichiometry"])
        try:
            check_energy_context(rows[name] for name in participants)
        except ValueError as exc:
            return str(exc)
    return None


def _path_at_condition(
    name: str, steps: list[dict[str, Any]], labels: list[str], target: Reservoir,
    unit_shifts: tuple[float, float], reference_issue: str | None,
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
        electrons = step["electrons_consumed"]
        electron_shift = electrons * unit_shifts[0]
        proton_shift = step["protons_consumed"] * unit_shifts[1]
        delta = math.fsum((step["reference_delta_g_ev"], electron_shift, proton_shift))
        key = step["step_id"]
        if not math.isfinite(delta):
            raise ValueError("che_nonfinite_step")
        # Apply the existing per-extent numerical tolerance, not a physical uncertainty band.
        tolerance = 1e-12 * max(map(abs, terms.values()))
        sign = "near_zero" if abs(delta) <= tolerance else "uphill" if delta > 0 else "downhill"
        if electrons:
            bound = target.potential_v - delta / electrons
            if not math.isfinite(bound):
                raise ValueError("che_nonfinite_limit")
            (upper if electrons > 0 else lower)[key] = bound
        elif sign == "uphill":
            uphill.append(key)
        evaluated.append(dict(step, electron_shift_ev=electron_shift, proton_shift_ev=proton_shift,
                              delta_g_ev=delta, delta_g_sign=sign, sign_tolerance_ev=tolerance))
    lo = max(lower.values(), default=None)
    hi = min(upper.values(), default=None)
    impossible = bool(uphill) or (lo is not None and hi is not None and lo > hi + 1e-12)
    output: dict[str, Any] = dict(path_id=name, steps=evaluated, potential_independent_uphill=uphill,
                                  limiting_potential_v=None, limiting_steps=[])
    if reference_issue:
        return dict(output, status="unresolved", blockers=[reference_issue])
    if not complete:
        return dict(output, status="unresolved")
    for carrier in ("electrons_consumed", "protons_consumed"):
        output["net_" + carrier] = _net_consumption([Fraction(str(step[carrier])) for step in evaluated])
    output["net_delta_g_ev"] = math.fsum(step["delta_g_ev"] for step in evaluated)
    output["net_stoichiometry"] = {
        key: value for key in labels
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


def _barrier_review(paths: dict[str, list[dict[str, Any]]], states: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Triage the written endpoints, not the existence or adequacy of any external saddle."""
    reviews = []
    for path_id, steps in paths.items():
        for step in steps:
            terms = step["stoichiometry"]
            electrons, protons = step.get("electrons_consumed"), step.get("protons_consumed")
            if step["status"] != "balanced":
                need = "resolve_step_evidence"
            elif electrons or protons:
                need = "carrier_transfer_model"
            elif len(terms) != 2 or set(terms.values()) != {-1, 1}:
                need = "explicit_whole_cell_endpoints"
            else:
                left, right = (states[k] for k in terms)
                if (not left.get("system_ref") or not left.get("sites")
                        or any(left.get(k) != right.get(k) for k in (
                            "system_ref", "sites", "charge", "reference_state", "reference_stoichiometry",
                        ))):
                    need = "verify_common_surface_and_reference"
                else:
                    need = "review_fixed_composition_hop"
            reviews.append(dict(
                path_id=path_id, step_id=step["step_id"], stoichiometry=terms,
                electrons_consumed=electrons, protons_consumed=protons, next_check=need,
            ))
    return dict(
        scope="CHE endpoints only; no external transition records searched",
        rate_comparison="Not determined. Neither net reaction free energy nor the largest uphill step "
        "identifies a rate or a unique transition state to compute first. Check each competing step "
        "for matched activation free energies and prefactors or rate constants under the same conditions.",
        activation_barriers_supplied=False, atom_mapping_verified=False, new_calculations_required=None,
        steps=reviews,
        guidance=dict(
            resolve_step_evidence="Resolve state issues and check the balanced reaction first.",
            carrier_transfer_model="Specify reservoir, transfer mechanism and potential-dependent barrier evidence; "
            "do not interpolate unequal CHE endpoints as an ordinary NEB.",
            explicit_whole_cell_endpoints="Define both complete atom-conserving endpoints before considering NEB.",
            verify_common_surface_and_reference="Check support, sites, charge and reaction references first.",
            review_fixed_composition_hop="Check cell, atom mapping and sites. Inspect existing mapped NEB/TS "
            "records, saddle mode, endpoint connectivity and thermal corrections before proposing calculations.",
        ),
    )


def che_profile(baseline: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    """Shift each declared state once. Connecting lines would imply unsupported barriers."""
    from chem_compute_core.scientific_plot import PlotDataset, PlotSource

    from .free_energy_plot import figure, path_figure, plateaus

    config = CHEProfile.model_validate(profile)
    if len(set(config.conditions)) != len(config.conditions):
        raise ValueError("che_duplicate_condition")
    rows, unavailable = _profile_rows(baseline, pathway_reference=config.reference_ref if config.pathways else None)
    declared = {key for path in config.pathways for step in path.steps for key in step.stoichiometry}
    zero = _bind_support_zero(config, rows, unavailable, declared)
    supplied = {row["state_id"] for row in rows}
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
        if any(layer.get("reference_state", config.reference_ref) != config.reference_ref
               for row in rows for layer in energy_source_layers(row)):
            raise ValueError("che_reference_state_mismatch")
        check_energy_context(rows)
    labels = [row["state_id"] for row in rows]
    if len({p.path_id for p in config.pathways}) != len(config.pathways):
        raise ValueError("che_duplicate_path_id")
    lookup = dict(zip(labels, rows, strict=True))
    try:
        paths = {}
        for path in config.pathways:
            bare = zero if zero and any(zero["state_id"] in step.stoichiometry for step in path.steps) else None
            paths[path.path_id] = [
                _step_evidence(step, lookup, config, unavailable, baseline["method_profile"], bare)
                for step in path.steps
            ]
    except ArithmeticError as exc:
        raise ValueError("che_nonfinite_step") from exc
    if config.plot_path_id is not None and config.plot_path_id not in paths:
        raise ValueError("che_plot_requires_declared_path_id")
    path_issues = {name: _path_reference_issue(steps, lookup) for name, steps in paths.items()}
    temperature = baseline["temperature_k"]
    reference = config.reference
    series = []
    datasets = []
    for index, target in enumerate(config.conditions):
        convention = ElectrochemicalReservoirConvention(
            potential_scale=target.scale, potential_reference_scale=reference.scale,
        )
        energies = []
        shifts = []
        sources = {}
        for row in rows:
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
            if config.plot_path_id is not None:
                continue
            sources[name] = {
                "evidence": row["evidence"], "baseline_ev": row["delta_g_ev"],
                "counts": consumed.model_dump(), "reference": reference.model_dump(),
                "condition": target.model_dump(), "temperature_k": temperature,
                **({"support_zero": zero} if zero and name == zero["state_id"] else {}),
            }
        series.append({"condition": target.model_dump(), "energies_ev": energies, "shifts": shifts})
        if paths:
            try:
                # Apply signed net stoichiometry, not a second shift to the plotted levels.
                unit_shifts = electrochemical_reservoir_corrections(
                    convention=convention, electrons_consumed=1, protons_consumed=1,
                    potential_v=target.potential_v, potential_reference_v=reference.potential_v,
                    ph=target.ph, ph_reference=reference.ph, temperature_k=temperature,
                )
                series[-1]["pathways"] = [
                    _path_at_condition(name, steps, labels, target, unit_shifts, path_issues[name])
                    for name, steps in paths.items()
                ]
            except ArithmeticError as exc:
                raise ValueError("che_nonfinite_step") from exc
        if config.plot_path_id is not None:
            continue
        datasets.append(PlotDataset(
            dataset_id=f"che-{index + 1}", points=plateaus(labels, energies, index, len(config.conditions)), y_unit="eV",
            label=f"{target.potential_v:g} V vs {target.scale}, pH {target.ph:g}",
            source=PlotSource(
                point_sources=sources, source_ref={"reference": config.reference_ref,
                    "method_profile": baseline["method_profile"]},
                data_note="Fixed-charge CHE levels relative to one reference. No transition barriers.",
            ),
        ))
    chart: dict[str, Any]
    if config.plot_path_id is None:
        # A state diagram compares *all* rows, even when independent paths
        # were checked separately. Do not plot unlike zeroes on a common axis.
        try:
            if paths:
                check_energy_context(rows)
        except ValueError as exc:
            chart = {"state_plot": {"status": "unresolved", "blockers": [str(exc)]}}
        else:
            chart = figure(labels, datasets, temperature)
    else:
        chart = path_figure(config.plot_path_id, series, lookup, reference.model_dump(),
                            config.reference_ref, baseline["method_profile"], temperature)
    if config.coverage_series:
        chart["coverage_energy_table"] = coverage_table(
            config.coverage_series, lookup,
            {name: (value.electrons, value.protons) for name, value in config.counts.items()},
            series, reference.model_dump(), config.reference_ref, temperature,
        )
        if config.coverage_series.plot:
            from .free_energy_coverage_plot import coverage_plot

            chart["coverage_energy_table"]["plot"] = coverage_plot(
                chart["coverage_energy_table"], lookup, config, baseline["method_profile"],
            )
    if config.potential_comparison is not None:
        chart["potential_comparison"] = compare_potentials(
            config.potential_comparison, series, temperature, lookup,
            reference.model_dump(), config.reference_ref, baseline["method_profile"],
        )
    return {
        "basis": config.basis, "reference": reference.model_dump(), "reference_ref": config.reference_ref,
        **({"kinetics_evaluated": False, "selectivity_evaluated": False,
            "pathway_model": "fixed_charge_che.v1", "barrier_review": _barrier_review(paths, lookup)} if paths else {}),
        **({"unshifted_states": sorted(unshifted)} if unshifted else {}),
        **({"support_zero": zero} if zero else {}),
        "state_order": labels, "series": series, "unit": "eV", "temperature_k": temperature,
        **chart,
    }
