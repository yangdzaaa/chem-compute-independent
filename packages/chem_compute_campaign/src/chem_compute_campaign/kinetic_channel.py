"""Read a single recorded NEB hop and prepare a linked, explicitly incomplete model."""

from collections.abc import Callable
from typing import Any, Literal

from ase.formula import Formula
from chem_compute_core.energy_evidence import energy_source_layers

from .kinetic_handoff import Input, Name
from .open_kinetics import Positive
from .periodic_handoff import _bind_signed_state, _checked_neb_barriers, bind_neb, review_periodic


class ChannelSelection(Input):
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
    anchor: str, record: dict[str, Any], selection: ChannelSelection, reference: dict[str, Any] | None,
) -> dict[str, Any]:
    """Use source endpoint names in both directions. Never infer identities from energy differences."""
    data = _receipt(record)
    if "neb_qualification" not in data:
        raise ValueError("kinetic_channel_requires_NEB_parent")
    proof = review_periodic(data)
    system = data["system_ref"]
    report = data["neb_qualification"]
    harmonic = report["harmonic_barriers"]
    if not {"forward", "reverse", "states"} <= harmonic.keys():
        return dict(status="unavailable", reason="directional_thermal_evidence_not_recorded")
    barriers, downhill = _checked_neb_barriers(report)
    observed = dict(
        task_id=anchor, qualification_id=proof["qualification_id"], system_ref=system,
        temperature_k=proof["temperature_k"], method_profile=proof["method_profile"],
        forward_barrier_ev=barriers[0], reverse_barrier_ev=barriers[1],
        reaction_free_energy_ev=barriers[0] - barriers[1], downhill_verified=downhill,
        scope="source_direction_harmonic_free_energy", constant_potential_verified=False,
    )
    missing = [key for key, value in selection.model_dump().items() if value is None]
    if selection.ts is None or missing:
        return dict(status="needs_mapping", observation=observed, missing=missing)

    if reference is None or selection.reference_from_task_id == anchor:
        raise ValueError("kinetic_channel_requires_distinct_free_energy_parent")
    table = _receipt(reference)
    if any(r["item"].get("system_ref", system) != system for r in (record, reference)):
        raise ValueError("kinetic_channel_system_mismatch")
    a, b = selection.initial, selection.final
    binding = dict(species=[a, b], system_ref=system)
    resolved, _ = _bind_signed_state({"species": {}}, dict(binding, free_energy=table))
    species = resolved["species"]
    if not isinstance(species, dict):
        raise ValueError("periodic_species_or_reference_mismatch")
    if (species[a]["charge"] != species[b]["charge"]
            or Formula(species[a]["formula"]).count() != Formula(species[b]["formula"]).count()
            or table["rows"][0]["reference_stoichiometry"] != table["rows"][1]["reference_stoichiometry"]):
        raise ValueError("kinetic_channel_requires_equal_composition_and_reference")
    profile = report["method_profile"]
    for row in table["rows"]:
        if (row["reference_state"] != selection.reference_state or row["temperature_k"] != harmonic["temperature_k"]
                or row["method_profile"] != profile["profile_id"]):
            raise ValueError("kinetic_channel_context_mismatch")
        sources = (row, row["static_sources"]["adsorbed"], row["static_sources"]["support"])
        if any(
            layer.get("method_version", profile["profile_version"]) != profile["profile_version"]
            for source in sources for layer in energy_source_layers(source)
        ):
            raise ValueError("kinetic_channel_method_version_mismatch")

    start, end = (a, b) if selection.direction == "forward" else (b, a)
    neb = selection.model_dump(exclude={"reference_from_task_id", "ts"})
    step = dict(
        ts=selection.ts, reactants={start: 1}, products={end: 1}, method_profile=profile["profile_id"],
        reference_state=selection.reference_state, temperature_k=harmonic["temperature_k"], unit="eV", neb=neb,
    )
    # Use exactly the single-point direction and thermal closure checks. Never copy
    # computed barriers to the patch: the consumer rebinds the original parents.
    check: Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]] = bind_neb
    bound, evidence = check(dict(species=species, steps=[
        dict(step, neb=dict(neb, report=report, method_version=profile["profile_version"])),
    ]))
    channel = evidence[selection.ts]
    forward = bound["steps"][0]["forward_barrier_ev"]
    delta = channel["network_reaction_ev"]
    if forward < delta:
        raise ValueError("negative_free_energy_barrier")
    required = ["task_id", "source_gate", "pools", "initial", "time_s", "residual_tolerance_s_inv",
                "remaining_species_and_reservoir_activities", "reservoir_exchange_steps"]
    if "modes" in harmonic["states"]["transition"]:
        step["imaginary_modes"] = 1  # Checked against every listed mode by bind_neb.
    else:
        required.append("steps[0].imaginary_modes")
    return dict(
        status="fragment", observation=observed, required=required,
        assumptions=dict(rate_model="Eyring", prefactor="k_B*T/h", transmission_coefficient=1.0,
                         endpoint_mapping="caller_supplied", geometry_equivalence_verified=False),
        reference=dict(
            state_g_ev={name: species[name]["g_ev"] for name in (a, b)}, direction=selection.direction,
            reaction_free_energy_ev=delta, forward_barrier_ev=forward, reverse_barrier_ev=forward - delta,
            reverse_barrier_adjustment_ev=channel["reverse_barrier_adjustment_ev"],
        ),
        item_patch=dict(
            task_family="microkinetics", system_ref=system, depends_on=[selection.reference_from_task_id, anchor],
            reference_from_task_id=selection.reference_from_task_id, neb_from_task_ids={selection.ts: anchor},
            handoff=dict(model="open", periodic_state=binding, steps=[step]),
        ),
    )
