"""Match as-written CHE steps in supplied receipts, never by step label or position."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Any

from chem_compute_core.electrochemistry import (
    ElectrochemicalReservoirConvention,
    electrochemical_reservoir_corrections,
    nernst_ev_per_ph,
)
from pydantic import Field

from .free_energy_checks import check_energy_context, formula_counts
from .free_energy_profile import (
    ReactionPath,
    ReactionStep,
    Reservoir,
    _Name,
    _profile_rows,
    _ProfileInput,
)
from .periodic_handoff import _finite_number


class PathSide(_ProfileInput):
    path_id: _Name
    segment_steps: list[_Name] | None = Field(
        default=None, min_length=1, max_length=32,
        description="Optional consecutive step IDs in recorded forward order; compare their net stoichiometry.",
    )
    receipts: dict[_Name, dict[str, Any]] = Field(
        min_length=1, description="Source ID to complete project_free_energy response, not a figure."
    )
    included_support: _Name | None = Field(
        default=None, description="Only if every surface net_formula includes one whole support, give its formula."
    )


class CHEAlignment(_ProfileInput):
    left: PathSide
    right: PathSide
    segment_to: _Name | None = Field(
        default=None, description="Left state ID. Compare both directed path prefixes through unique formation "
        "of this state and its state_map counterpart, instead of specifying segment_steps.",
    )
    state_map: dict[_Name, _Name] = Field(min_length=2, description="Explicit left to right state correspondence.")


def _checked_step(step, states, side, target, reference, temperature):
    """Reconcile the recorded difference and both carrier corrections with the selected rows."""
    terms = step.stoichiometry
    check_energy_context(states[k] for k in terms)
    signature, conventions = {}, {}
    references = defaultdict(list)
    for name in terms:
        state = states[name]
        # Whole support references cancel in a surface hop. Retain any
        # uncancelled gas terms even when both receipts call the origin CHE.
        for key, coefficient in state["reference_stoichiometry"].items():
            references[key].append(terms[name] * coefficient)
        atoms = Counter(formula_counts(state["net_formula"], "invalid_step_formula"))
        if side.included_support and state["sites"]:
            atoms.subtract(formula_counts(side.included_support, "invalid_included_support"))
            if min(atoms.values()) < 0:
                raise ValueError("included_support_not_in_state")
        signature[name] = dict(
            composition=dict(+atoms), charge=state["charge"], site_counts=sorted(state["sites"].values()),
        )
        conventions[name] = dict(
            standard_state=state.get("standard_state"), method_version=state.get("method_version"),
            energy_reference=state.get("energy_reference"),
        )
    shifts = electrochemical_reservoir_corrections(
        convention=ElectrochemicalReservoirConvention(
            potential_scale=target.scale, potential_reference_scale=reference.scale),
        electrons_consumed=1, protons_consumed=1, potential_v=target.potential_v,
        potential_reference_v=reference.potential_v, ph=target.ph, ph_reference=reference.ph,
        temperature_k=temperature,
    )
    baseline = math.fsum(states[k]["delta_g_ev"] * n for k, n in terms.items())
    net_refs = {k: n for k, values in references.items() if (n := math.fsum(values))}
    return signature, conventions, net_refs, baseline, shifts


def _segment(points, states, side, target, reference, temperature):
    """Cancel only identical intermediate IDs after validating every constituent step."""
    steps = [ReactionStep(step_id=p["step_id"], stoichiometry=p["stoichiometry"]) for p in points]
    ReactionPath(path_id=side.path_id, steps=steps)
    names = dict.fromkeys(k for step in steps for k in step.stoichiometry)
    check_energy_context(states[k] for k in names)
    terms = {k: v for k in names if (v := math.fsum(step.stoichiometry.get(k, 0) for step in steps))}
    net = ReactionStep(step_id=steps[0].step_id, stoichiometry=terms)
    identity, conventions, refs, _, _ = _checked_step(net, states, side, target, reference, temperature)
    ids = [step.step_id for step in steps]
    point = dict(points[0], step_id=" -> ".join(ids), segment_steps=ids,
                 components=points, stoichiometry=terms, net_reference_stoichiometry=refs,
                 system_refs={k: states[k].get("system_ref") for k in terms},
                 largest_step_delta_g_ev=max(p["delta_g_ev"] for p in points))
    for key in ("delta_g_ev", "electrons_consumed", "protons_consumed"):
        point[key] = math.fsum(p[key] for p in points)
    return point, conventions, identity


def _prefix(steps, endpoint):
    """Use the recorded start, not an inferred shortest route or a visit chosen from a loop."""
    hits = [i for i, step in enumerate(steps) if step["stoichiometry"].get(endpoint, 0) > 0]
    if len(hits) != 1:
        raise ValueError("ambiguous_segment_endpoint" if hits else "segment_endpoint_not_produced")
    seen = set()
    prefix = steps[:hits[0] + 1]
    for step in prefix:
        terms = step["stoichiometry"]
        if any(k in seen and n > 0 for k, n in terms.items()):
            raise ValueError("repeated_state_requires_explicit_segment_steps")
        seen.update(terms)
    return [step["step_id"] for step in prefix]


def _record(side, receipt, source, mapping, unmatched, endpoint):
    profile = receipt["che_profile"]
    temperature = receipt["temperature_k"]
    if (receipt["status"] not in ("ok", "partial") or receipt["unit"] != "eV"
            or profile["unit"] != "eV" or profile["temperature_k"] != temperature
            or profile["pathway_model"] != "fixed_charge_che.v1"
            or profile["basis"] != "cumulative_from_common_reference"):
        raise ValueError("signed_CHE_receipt_required")
    reference = Reservoir.model_validate(profile["reference"])
    rows, missing = _profile_rows(receipt, pathway_reference=profile["reference_ref"])
    states = {row["state_id"]: row for row in rows}
    context = dict(reference=reference.model_dump(), reference_ref=profile["reference_ref"],
                   method_profile=receipt["method_profile"])
    if not profile["series"]:
        raise ValueError("missing_conditions")
    for series in profile["series"]:
        target = Reservoir.model_validate(series["condition"])
        entry = dict(source, condition=dict(target.model_dump(), temperature_k=temperature))
        paths = [p for p in series["pathways"] if p["path_id"] == side.path_id]
        if len(paths) != 1 or not paths[0]["steps"]:
            unmatched.append(dict(entry, reason="missing_or_ambiguous_path"))
            continue
        path = paths[0]
        selected = side.segment_steps
        if endpoint is not None:
            entry["segment_to"] = endpoint
            try:
                selected = _prefix(path["steps"], endpoint)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                unmatched.append(dict(entry, reason=str(exc)))
                continue
        rows = list(enumerate(path["steps"]))
        if selected:
            rows = [(i, raw) for i, raw in rows if raw["step_id"] in selected]
            if ([raw["step_id"] for _, raw in rows] != selected
                    or rows[-1][0] - rows[0][0] + 1 != len(selected)):
                unmatched.append(dict(entry, segment_steps=selected, reason="expected_consecutive_directed_steps"))
                continue
        checked = []
        for index, raw in rows:
            point = dict(entry, path_status=path["status"], step_index=index, step_id=raw["step_id"],
                         stoichiometry=raw["stoichiometry"])
            terms = raw["stoichiometry"]
            if raw["status"] != "balanced" or not terms.keys() <= states.keys():
                unmatched.append(dict(point, reason="unresolved_step", blockers=raw.get("blockers", []),
                                      state_issues={**raw.get("state_issues", {}),
                                                    **{k: missing.get(k, "missing_state") for k in terms if k not in states}}))
                continue
            try:
                step = ReactionStep(step_id=raw["step_id"], stoichiometry=terms)
                identity, conventions, refs, base, shifts = _checked_step(
                    step, states, side, target, reference, temperature)
                ne, nh = raw["electrons_consumed"], raw["protons_consumed"]
                if not _finite_number(ne) or not _finite_number(nh):
                    raise ValueError("invalid_carrier_count")
                tol = 1e-12 * min(1.0, max(map(abs, terms.values())))
                charge = math.fsum(identity[k]["charge"] * n for k, n in terms.items())
                hydrogen = math.fsum(identity[k]["composition"].get("H", 0) * n for k, n in terms.items())
                if abs(charge + ne - nh) > tol or abs(hydrogen - nh) > tol:
                    raise ValueError("carrier_balance_mismatch")
                parts = (base, ne * shifts[0], nh * shifts[1])
                expected = (*parts, math.fsum(parts))
                fields = ("reference_delta_g_ev", "electron_shift_ev", "proton_shift_ev", "delta_g_ev")
                if not all(_finite_number(raw[k]) and math.isclose(raw[k], v, abs_tol=1e-9, rel_tol=0)
                           for k, v in zip(fields, expected, strict=True)):
                    raise ValueError("step_energy_mismatch")
            except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as exc:
                unmatched.append(dict(point, reason=str(exc)))
                continue
            point.update(net_reference_stoichiometry=refs, delta_g_ev=raw["delta_g_ev"], electrons_consumed=ne, protons_consumed=nh,
                         system_refs={k: states[k].get("system_ref") for k in terms})
            checked.append((point, conventions, identity))
        if selected:
            if len(checked) != len(selected):
                continue
            try:
                checked = [_segment([item[0] for item in checked], states, side, target, reference, temperature)]
            except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
                unmatched.append(dict(entry, segment_steps=selected, reason=str(exc)))
                continue
        for point, conventions, identity in checked:
            terms = point["stoichiometry"]
            if not terms.keys() <= mapping.keys():
                unmatched.append(dict(point, reason="unmapped_state"))
                continue
            key = (temperature, target, tuple(sorted((mapping[k], v) for k, v in terms.items())))
            method = dict(context, conventions={mapping[k]: v for k, v in conventions.items()})
            yield key, (point, method, {mapping[k]: v for k, v in identity.items()})


def _explain_unpaired(candidates):
    """Diagnose equivalent notation only; never relax the exact-condition join."""
    groups = defaultdict(lambda: {"left": [], "right": []})
    for (temperature, target, terms), point, context, identity in candidates:
        pivot = Fraction(str(terms[0][1]))
        ratios = tuple((k, Fraction(str(v)) / pivot) for k, v in terms)
        she = target.potential_v
        if target.scale == "RHE":
            she -= target.ph * nernst_ev_per_ph(temperature)
        group = groups[temperature, target.ph, ratios]
        group[point["side"]].append((point, target, she, pivot, context, identity))

    def peers(record, others):
        _, target, she, *_ = record
        return [other for other in others if other[1] == target or (
            other[1].scale != target.scale and abs(other[2] - she) <= 1e-12
        )]

    for group in groups.values():
        for left in group["left"]:
            possible = peers(left, group["right"])
            if len(possible) != 1 or len(peers(possible[0], group["left"])) != 1:
                continue
            right = possible[0]
            a, b = left[0], right[0]
            factor = right[3] / left[3]
            refs = a["net_reference_stoichiometry"]
            if left[4:] != right[4:] or refs.keys() != b["net_reference_stoichiometry"].keys():
                continue
            if any(Fraction(str(x[key])) * factor != Fraction(str(y[key])) for x, y, keys in (
                (a, b, ("electrons_consumed", "protons_consumed")),
                (refs, b["net_reference_stoichiometry"], refs),
            ) for key in keys):
                continue
            if factor < 0:
                reason = "opposite_reaction_direction"
            elif left[1].scale != right[1].scale:
                reason = "equivalent_potential_different_scale"
            else:
                reason = "different_reaction_extent"
            for point, peer in ((a, b), (b, a)):
                point.update(reason=reason, counterpart={key: peer[key] for key in (
                    "source", "path_id", "step_id", "condition")})
            if reason == "different_reaction_extent":
                # The left equation is a named extent, not one electron or one product.
                try:
                    ratio = float(factor)
                    normalized = float(Fraction(str(b["delta_g_ev"])) / factor)
                except OverflowError:
                    continue
                if ratio > 0:
                    a.update(extent_relative_to_left=1.0, delta_g_per_left_extent_ev=a["delta_g_ev"])
                    b.update(extent_relative_to_left=ratio, delta_g_per_left_extent_ev=normalized)


def compare_che_steps(data):
    request = CHEAlignment.model_validate(data)
    mapping = request.state_map
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("one_to_one_CHE_state_map_required")
    endpoints = {}
    if request.segment_to is not None:
        if request.left.segment_steps or request.right.segment_steps:
            raise ValueError("choose_segment_to_or_segment_steps")
        if request.segment_to not in mapping:
            raise ValueError("segment_to_requires_mapped_left_state")
        endpoints = {"left": request.segment_to, "right": mapping[request.segment_to]}
    unmatched, pairs, sources, candidates = [], [], [], []
    conditions = defaultdict(set)
    groups = defaultdict(lambda: {"left": [], "right": []})
    for label, side, translate in (("left", request.left, mapping),
                                   ("right", request.right, {v: v for v in mapping.values()})):
        for name, receipt in side.receipts.items():
            digest = hashlib.sha256(json.dumps(receipt, sort_keys=True, allow_nan=False).encode()).hexdigest()
            source = dict(side=label, source=name, path_id=side.path_id)
            profile = receipt.get("che_profile") or {}
            sources.append(dict(source, receipt_sha256=digest, included_support=side.included_support,
                                method_profile=receipt.get("method_profile"), temperature_k=receipt.get("temperature_k"),
                                reference=profile.get("reference") if isinstance(profile, dict) else None,
                                reference_ref=profile.get("reference_ref") if isinstance(profile, dict) else None))
            try:
                entries = list(_record(side, receipt, source, translate, unmatched, endpoints.get(label)))
            except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as exc:
                unmatched.append(dict(source, reason=str(exc)))
                continue
            for key, entry in entries:
                conditions[key[:2]].add(label)
                groups[key][label].append(entry)
    for key, bucket in groups.items():
        left, right = bucket["left"], bucket["right"]
        if len(left) != 1 or len(right) != 1:
            reason = "missing_reaction" if len(conditions[key[:2]]) == 2 else "no_usable_matching_condition"
            if max(len(left), len(right)) > 1:
                reason = "ambiguous_step"
        else:
            a, b = left[0][0], right[0][0]
            if any(a[k] != b[k] for k in ("electrons_consumed", "protons_consumed")):
                reason = "carrier_mismatch"
            elif left[0][1] != right[0][1] or a["net_reference_stoichiometry"] != b["net_reference_stoichiometry"]:
                reason = "method_or_reference_mismatch"
            elif left[0][2] != right[0][2]:
                reason = "mapped_state_mismatch"
            else:
                pairs.append(dict(left=a, right=b, right_minus_left_ev=b["delta_g_ev"] - a["delta_g_ev"]))
                continue
        for point, context, identity in left + right:
            point["reason"] = reason
            unmatched.append(point)
            if len(left) + len(right) == 1:
                candidates.append((key, point, context, identity))
    _explain_unpaired(candidates)
    return dict(type="che_step_comparison", unit="eV", state_map=mapping, sources=sources,
                status=("partial" if pairs else "unavailable") if unmatched else "ok",
                pairs=pairs, unmatched=unmatched, solver_invocations=0, kinetics_evaluated=False,
                selectivity_evaluated=False, scope="as_written_exact_conditions_user_mapped_states")
