"""Read recorded NEB hops and prepare a linked, explicitly incomplete model."""

import math
from collections.abc import Callable
from typing import Any, Literal

from ase.formula import Formula
from chem_compute_core.energy_evidence import energy_source_layers
from pydantic import Field

from .free_energy_checks import signed_energy_kind
from .kinetic_handoff import ClosedTiming, Input, Name
from .kinetic_pathways import SurfacePath, path_report
from .open_kinetics import Positive
from .periodic_handoff import _bind_signed_state, _checked_neb_barriers, bind_neb, review_periodic


class SurfaceHop(Input):
    task_id: Name
    ts: Name
    initial: Name
    final: Name
    direction: Literal["forward", "reverse"]
    tolerance_ev: Positive
    require_verified_downhill: bool = False


class PredictionPair(Input):
    """Two recorded open or two closed models from a common signed table. Select endpoint amounts and/or TS rates."""

    compare_task_id: Name
    time_s: float | None = Field(default=None, ge=0, description="Exact recorded time in both models.")
    surface: list[Name] = Field(default_factory=list)
    reservoirs: list[Name] = Field(default_factory=list, description="Open models: signed net production and yield.")
    channels: list[Name] = Field(default_factory=list)


class ChannelSelection(Input):
    """bridge_batch snapshot_page.inspect.kinetic_channel on a saved NEB review.

    Omit the mapping to see missing fields. Supplying reference_from_task_id
    previews the adsorption table; complete the mapping for a linked fragment.
    Initial/final always name the source endpoints, even for reverse direction.
    All channels share the reference state and jointly cover the signed table
    when preparing a model. For a minima-only path review, inspect the signed
    table task itself and supply pathways without a NEB mapping.
    """

    prediction: PredictionPair | None = None
    additional_channels: list[SurfaceHop] = Field(default_factory=list, max_length=255)
    pathways: list[SurfacePath] = Field(
        default_factory=list, max_length=16, description="Optional path review instead of a model fragment. "
        "Save the same snapshot inspection task with visualization_scientific_plot for editable JSON or CSV.",
    )
    zero_state: Name | None = Field(default=None, description="Common signed minimum; required if starts differ.")
    state_offset: int = Field(default=0, ge=0)
    reference_from_task_id: Name | None = None
    ts: Name | None = None
    initial: Name | None = None
    final: Name | None = None
    direction: Literal["forward", "reverse"] | None = None
    reference_state: Name | None = None
    tolerance_ev: Positive | None = None
    require_verified_downhill: bool = False


def _receipt(record: dict[str, Any]) -> dict[str, Any]:
    item = record["item"]
    if item.get("task_family") != "periodic_review" or record["result"].get("status") != "ok":
        raise ValueError("kinetic_channel_requires_completed_periodic_reviews")
    data: dict[str, Any] = item["handoff"]
    return data


def recorded_channel(
    anchor: str, records: dict[str, dict[str, Any]], selection: ChannelSelection,
) -> dict[str, Any]:
    """Use source endpoint names in both directions. Never infer identities from energy differences."""
    if selection.prediction is not None:
        from .kinetic_contrast import recorded_pair

        if selection.model_dump(exclude_defaults=True, exclude={"prediction"}):
            raise ValueError("choose_prediction_or_neb_mapping")
        pair = selection.prediction
        return recorded_pair(
            anchor, pair.compare_task_id, records, pair.surface, pair.channels, pair.time_s, pair.reservoirs,
        )
    record = records[anchor]
    data = _receipt(record)
    if selection.pathways and data.get("rows"):
        # Reuse the complete signed-state checks. Do not ask for a dummy saddle
        # or allow an intended mapping to disappear on a table-only request.
        if selection.model_dump(
            exclude_defaults=True, exclude={"pathways", "zero_state", "reference_state"},
        ):
            raise ValueError("kinetic_channel_mapping_requires_NEB_parent")
        rows = data["rows"]
        system = rows[0]["system_ref"]
        if record["item"].get("system_ref", system) != system:
            raise ValueError("kinetic_channel_system_mismatch")
        _bind_signed_state({"species": {}}, dict(
            species=[row["state_id"] for row in rows], system_ref=system, free_energy=data,
        ))
        result = path_report(selection.pathways, selection.zero_state, data, anchor, {})
        if selection.reference_state is not None and selection.reference_state != result["reference_state"]:
            raise ValueError("kinetic_channel_context_mismatch")
        return result
    if "neb_qualification" not in data:
        raise ValueError("kinetic_channel_requires_NEB_parent")
    proof = review_periodic(data)
    system = data["system_ref"]
    report = data["neb_qualification"]
    harmonic = report["harmonic_barriers"]
    if not {"forward", "reverse", "states"} <= harmonic.keys():
        return dict(status="unavailable", reason="directional_thermal_evidence_not_recorded")
    barriers, downhill = _checked_neb_barriers(report)
    images = report.get("image_ids")
    coordinates = report.get("reaction_coordinates_angstrom")
    peak = report["transition_image_id"]
    observed = dict(
        task_id=anchor, qualification_id=proof["qualification_id"], system_ref=system,
        temperature_k=proof["temperature_k"], method_profile=proof["method_profile"],
        electronic_path=dict(
            checked=proof["electronic_path_checked"],
            energy_convention=report.get("energy_convention"),
            initial_image_id=images[0] if images else None, final_image_id=images[-1] if images else None,
            transition_image_id=peak,
            transition_coordinate_angstrom=coordinates[images.index(peak)] if coordinates else None,
            forward_barrier_ev=report["forward_barrier_ev"], reverse_barrier_ev=report["reverse_barrier_ev"],
        ),
        forward_barrier_ev=barriers[0], reverse_barrier_ev=barriers[1],
        reaction_free_energy_ev=barriers[0] - barriers[1], downhill_verified=downhill,
        scope="source_direction_harmonic_free_energy", constant_potential_verified=False,
    )
    missing = [key for key, value in selection.model_dump(exclude={"zero_state", "prediction"}).items() if value is None]
    source = selection.reference_from_task_id
    if source is None:
        return dict(status="needs_mapping", observation=observed, missing=missing)
    reference = records[source]
    table = _receipt(reference)
    if source == anchor or not table.get("rows"):
        raise ValueError("kinetic_channel_requires_distinct_free_energy_parent")
    if selection.ts is None or missing:
        start = selection.state_offset
        rows = table["rows"]
        preview = []
        for row in rows[start:start + 12]:
            kind = signed_energy_kind(row)
            value = "delta_static_ev" if kind == "electronic" else "delta_g_ev"
            fields = ("state_id", "net_formula", "sites", "charge", "reference_state", value)
            preview.append(dict(energy_kind=kind, **{k: row[k] for k in fields if k in row}))
        return dict(
            status="needs_mapping", observation=observed, missing=missing,
            reference_options=dict(
                task_id=source, method_profile=table["method_profile"], temperature_k=table["temperature_k"],
                unit=table["unit"], state_count=len(rows), offset=start, states=preview,
                next_offset=start + 12 if start + 12 < len(rows) else None,
            ),
        )

    first = SurfaceHop.model_validate(dict(task_id=anchor, **selection.model_dump(
        exclude={"reference_state", "reference_from_task_id", "state_offset", "additional_channels", "pathways", "zero_state", "prediction"},
    )))
    hops = [first, *selection.additional_channels]
    sources = [source, *(hop.task_id for hop in hops)]
    if len(set(sources)) != len(sources) or len({hop.ts for hop in hops}) != len(hops):
        raise ValueError("kinetic_channel_requires_distinct_sources_and_transition_states")
    if any(records[key]["item"].get("system_ref", system) != system for key in sources):
        raise ValueError("kinetic_channel_system_mismatch")
    names = list(dict.fromkeys(name for hop in hops for name in (hop.initial, hop.final)))
    if selection.pathways:
        names = [row["state_id"] for row in table["rows"]]
    if selection.pathways and (missing := table.get("unavailable_states")):
        # A dropped minimum invalidates both adjoining mappings, not independent hops.
        hops = [hop for hop in hops if hop.initial not in missing and hop.final not in missing]
    binding = dict(species=names, system_ref=system)
    resolved, _ = _bind_signed_state({"species": {}}, dict(binding, free_energy=table))
    species = resolved["species"]
    if not isinstance(species, dict):
        raise ValueError("periodic_species_or_reference_mismatch")
    profile = report["method_profile"]
    references = {}
    for row in table["rows"]:
        if (row["reference_state"] != selection.reference_state or row["temperature_k"] != harmonic["temperature_k"]
                or row["method_profile"] != profile["profile_id"]):
            raise ValueError("kinetic_channel_context_mismatch")
        points = (row, row["static_sources"]["adsorbed"], row["static_sources"]["support"])
        if any(
            layer.get("method_version", profile["profile_version"]) != profile["profile_version"]
            for point in points for layer in energy_source_layers(point)
        ):
            raise ValueError("kinetic_channel_method_version_mismatch")
        references[row["state_id"]] = row["reference_stoichiometry"]

    steps = []
    linked = []
    for hop in hops:
        parent = _receipt(records[hop.task_id])
        if "neb_qualification" not in parent or parent.get("system_ref") != system:
            raise ValueError("kinetic_channel_system_mismatch")
        observed_report = parent["neb_qualification"]
        a, b = hop.initial, hop.final
        if (species[a]["charge"] != species[b]["charge"]
                or Formula(species[a]["formula"]).count() != Formula(species[b]["formula"]).count()
                or references[a] != references[b]):
            raise ValueError("kinetic_channel_requires_equal_composition_and_reference")
        reactant, product = (a, b) if hop.direction == "forward" else (b, a)
        neb = dict(hop.model_dump(exclude={"task_id", "ts"}), reference_state=selection.reference_state)
        step = dict(
            ts=hop.ts, reactants={reactant: 1}, products={product: 1}, method_profile=profile["profile_id"],
            reference_state=selection.reference_state, temperature_k=harmonic["temperature_k"], unit="eV", neb=neb,
        )
        if "modes" in observed_report["harmonic_barriers"]["states"]["transition"]:
            step["imaginary_modes"] = 1  # bind_neb checks every listed mode before releasing the patch.
        steps.append(step)
        linked.append(dict(step, neb=dict(neb, report=observed_report, method_version=profile["profile_version"])))

    # Check all steps together as in the single-point consumer, including shared
    # enthalpies and unique qualifications. Preserve links, not copied barriers.
    check: Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]] = bind_neb
    bound, evidence = check(dict(species=species, steps=linked))
    audit = {}
    for hop, resolved_step in zip(hops, bound["steps"], strict=True):
        channel = evidence[hop.ts]
        forward = resolved_step["forward_barrier_ev"]
        delta = channel["network_reaction_ev"]
        if forward < delta:
            raise ValueError("negative_free_energy_barrier")
        audit[hop.ts] = dict(
            direction=hop.direction, qualification_id=channel["qualification_id"],
            reactant=next(iter(resolved_step["reactants"])), product=next(iter(resolved_step["products"])),
            reaction_free_energy_ev=delta, forward_barrier_ev=forward, reverse_barrier_ev=forward - delta,
            reverse_barrier_adjustment_ev=channel["reverse_barrier_adjustment_ev"],
        )

    def fragment(selected_steps: list[dict[str, Any]], state_binding: dict[str, Any]) -> dict[str, Any]:
        links = {hop.ts: hop.task_id for hop in hops}
        parents = {step["ts"]: links[step["ts"]] for step in selected_steps}
        required = ["task_id", "gate_status", "pools", "initial", "time_s", "residual_tolerance_s_inv",
                    "remaining_species_and_reservoir_activities", "reservoir_exchange_steps"]
        required.extend(f"steps[{i}].imaginary_modes" for i, step in enumerate(selected_steps)
                        if "imaginary_modes" not in step)
        result = dict(
            status="fragment", required=required,
            assumptions=dict(rate_model="Eyring", prefactor="k_B*T/h", transmission_coefficient=1.0,
                             endpoint_mapping="caller_supplied", geometry_equivalence_verified=False),
            item_patch=dict(
                task_family="microkinetics", system_ref=system, depends_on=[source, *parents.values()],
                reference_from_task_id=source, neb_from_task_ids=parents,
                handoff=dict(model="open", periodic_state=state_binding, steps=selected_steps),
            ),
        )
        if all(list(species[n]["sites"].values()) == [1] for n in state_binding.get(
            "selected_species", state_binding.get("species", []),
        )):
            result["closed_alternative"] = dict(
                model="closed", initial_basis="explicit_fractions_sum_to_one", reservoir_exchange=False,
                required=["task_id", "gate_status", "initial", "time_s",
                          *(key for key in required if key.endswith(".imaginary_modes"))],
            )
        return result

    if selection.pathways:
        transitions = {}
        for hop in hops:
            proof = evidence[hop.ts]
            transitions[hop.ts] = dict(
                **audit[hop.ts], initial=hop.initial, final=hop.final,
                evidence=dict(
                    task_id=hop.task_id, binding_direction=hop.direction,
                    source_forward_barrier_ev=proof["forward"]["harmonic_free_energy_barrier_ev"],
                    source_reverse_barrier_ev=proof["reverse"]["harmonic_free_energy_barrier_ev"],
                    binding_reverse_adjustment_ev=audit[hop.ts]["reverse_barrier_adjustment_ev"],
                    **{k: proof[k] for k in (
                        "qualification_id", "frequency_sha256", "tolerance_ev", "downhill_relaxations_verified",
                        "full_frequency_modes_checked", "transition_image_id",
                    )},
                ),
            )
        result = path_report(selection.pathways, selection.zero_state, table, source, transitions)
        indexed = {step["ts"]: step for step in steps}
        for route in result["pathways"]:
            if route["status"] != "mapped":
                continue
            # An already reversible step is included once even for a return
            # traversal. Retain its declared binding direction and closure.
            levels = route["levels"]
            names = list(dict.fromkeys(row["name"] for row in levels[::2]))
            channels = dict.fromkeys(row["name"] for row in levels[1::2])
            route["kinetic_fragment"] = fragment(
                [indexed[key] for key in channels], dict(system_ref=system, selected_species=names),
            )
        return result
    return dict(
        **fragment(steps, binding), observation=observed,
        reference=dict(state_g_ev={name: species[name]["g_ev"] for name in names},
                       **(audit[first.ts] if len(hops) == 1 else {"channels": audit})),
    )


class ClosedHops(ClosedTiming):
    model: Literal["closed"]
    periodic_state: dict[str, Any]
    steps: list[dict[str, Any]] = Field(min_length=1)
    initial: dict[Name, float] = Field(min_length=2, max_length=128)


def closed_hops(data: dict[str, Any]) -> dict[str, Any]:
    """Closed, singly occupied isomers, without a fabricated gas exchange step or TS energy row."""
    from .kinetic_handoff import solve_closed
    from .kinetic_pathways import check_minima
    from .open_kinetics import Reaction

    cfg = ClosedHops.model_validate(data)
    initial = cfg.initial
    if min(initial.values()) < 0 or max(initial.values()) > 1 or abs(math.fsum(initial.values()) - 1) > 1e-12:
        raise ValueError("invalid_initial_site_balance")
    resolved, mapped = _bind_signed_state({"species": {}}, cfg.periodic_state)
    species = resolved["species"]
    if not isinstance(species, dict) or species.keys() != initial.keys():
        raise ValueError("closed_initial_requires_every_selected_state")
    table = cfg.periodic_state["free_energy"]
    rows = {row["state_id"]: row for row in table["rows"]}
    origin = rows[next(iter(initial))]
    if list(origin["sites"].values()) != [1]:
        raise ValueError("closed_hops_require_one_occupied_site")
    common = check_minima(rows, origin, set(initial))
    check: Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]] = bind_neb
    bound, evidence = check(dict(species=species, steps=cfg.steps))
    rates = []
    endpoints: set[str] = set()
    versions = set()
    for raw, item in zip(cfg.steps, bound["steps"], strict=True):
        if "neb" not in raw:
            raise ValueError("closed_hop_requires_neb")
        step = Reaction.model_validate(item)
        if step.coverage_barrier is not None or step.connectivity_evidence != evidence[step.ts]["qualification_id"]:
            raise ValueError("closed_hop_requires_fixed_qualified_neb")
        a, b = next(iter(step.reactants)), next(iter(step.products))
        endpoints.update((a, b))
        versions.add(raw["neb"]["method_version"])
        if any(getattr(step, k) != origin[k] for k in ("temperature_k", "unit", "method_profile", "reference_state")):
            raise ValueError("kinetic_channel_context_mismatch")
        delta = species[b]["g_ev"] - species[a]["g_ev"]
        rates.append(dict(
            reactant=a, product=b, ts=step.ts, reaction_ev=delta,
            forward_barrier_ev=step.forward_barrier_ev, reverse_barrier_ev=step.forward_barrier_ev - delta,
            connectivity_evidence=step.connectivity_evidence, neb_evidence=evidence[step.ts],
        ))
    if endpoints != initial.keys() or len(evidence) != len(rates) or evidence.keys() & endpoints:
        raise ValueError("inconsistent_network_states")
    for name in endpoints:
        row = rows[name]
        for point in (row, row["static_sources"]["adsorbed"], row["static_sources"]["support"]):
            versions.update(layer["method_version"] for layer in energy_source_layers(point) if "method_version" in layer)
    if len(versions) != 1:
        raise ValueError("kinetic_channel_method_version_mismatch")
    result, _ = solve_closed(initial, cfg, table["temperature_k"], rates)
    return dict(
        result, method_profile=table["method_profile"], periodic_state=mapped,
        reference=dict(site=next(iter(origin["sites"])), common_support_frame=common,
                       **{k: origin[k] for k in ("reference_state", "reference_stoichiometry", "net_formula", "charge")}),
        state_g_ev={name: s["g_ev"] for name, s in species.items()},
        endpoint_mapping="caller_supplied", geometry_equivalence_verified=False, observations=[],
    )
