"""Bind selected trajectory frames to the explicit VASP renderer."""

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from io import StringIO
from itertools import pairwise
from pathlib import PurePath
from sys import float_info
from typing import Any, Protocol, TypeGuard

import numpy as np
from ase.io import read
from chem_compute_core.energy_evidence import (
    endpoint_preserved,
    energy_evidence_issue,
    energy_source_layers,
    same_evidence_value,
    species_metric_issue,
)

from .free_energy_checks import reaction_identity_issue, reaction_source_layers


def periodic_plan(selected, settings, result, render):
    if not isinstance(settings, dict) or "md_source" not in selected:
        raise ValueError("explicit_periodic_settings_and_md_source_required")
    request = dict(settings)
    atoms = read(StringIO(selected["poscar"]), format="vasp")
    symbols = atoms.get_chemical_symbols()
    elements = request["potcar_policy"]["element_order"]
    if len(elements) != len(set(elements)) or set(elements) != set(symbols):
        raise ValueError("potential_species_mismatch")
    order = sorted(range(len(symbols)), key=lambda i: elements.index(symbols[i]))
    tags = request["incar_tags"]
    if not isinstance(tags, dict) or any(k.upper() != k for k in tags):
        raise ValueError("explicit_uppercase_incar_tags_required")
    if order != list(range(len(order))) and {"MAGMOM", "M_CONSTR"} & tags.keys():
        raise ValueError("per_atom_tags_require_presorted_geometry")
    flags = request["selective_dynamics_flags"]
    if len(flags) != len(order):
        raise ValueError("constraint_count_mismatch")
    request["selective_dynamics_flags"] = [flags[i] for i in order]
    ids = [selected["particle_ids"][i] for i in order]
    atoms = atoms[order]
    labels = atoms.get_chemical_symbols()
    source = selected["md_source"]
    key = hashlib.sha256(json.dumps([source, ids], sort_keys=True).encode()).hexdigest()
    ref = "md." + key
    if selected["type"] == "aimd":
        if (
            tags.get("IBRION") != 0
            or type(tags.get("NBLOCK", 1)) is not int
            or not 1 <= tags.get("NBLOCK", 1) <= tags.get("NSW", 0)
            or tags.get("NSW", 0) <= 0
            or tags.get("POTIM", 0) <= 0
            or tags.get("TEBEG") != (source.get("replicas") or [source])[0]["temperature_k"]
        ):
            raise ValueError("aimd_settings_or_temperature_mismatch")
    elif tags.get("NSW") != 0:
        raise ValueError("explicit_static_nsw_zero_required")
    fields = dict(
        source_refs=[ref],
        coordinate_mode="cartesian",
        lattice_vectors_angstrom=atoms.cell.tolist(),
        canonical_structure=dict(
            canonical_object_id=ref,
            source_artifact_ref=dict(ref_id=ref, ref_type="artifact"),
            representation_kind="periodic_structure",
            element_symbols=labels,
            coordinate_units="angstrom",
            coordinate_ref=dict(ref_id=ref + ".xyz", ref_type="coordinate_set"),
            charge=request.pop("charge"),
            spin_multiplicity=request.pop("spin_multiplicity"),
            provenance_refs=[dict(ref_id=ref, ref_type="provenance_event")],
            periodic_boundary_flags=[True] * 3,
        ),
        coordinate_set=dict(
            coordinate_set_id=ref + ".xyz",
            coordinate_system="cartesian",
            unit="angstrom",
            atom_labels=labels,
            coordinates=atoms.positions.tolist(),
            source_ref=dict(ref_id=ref, ref_type="canonical_structure"),
        ),
    )
    if fields.keys() & request.keys():
        raise ValueError("geometry_override")
    rendered = render({"request": request | fields})
    files = {f["relative_path"]: f for f in rendered["render_receipt"]["rendered_files"]}
    check = read(StringIO(files["POSCAR"]["content"]), format="vasp")
    if (
        check.get_chemical_symbols() != labels
        or not np.allclose(check.cell.array, atoms.cell.array, rtol=0, atol=1e-8)
        or not np.allclose(check.positions, atoms.positions, rtol=0, atol=1e-8)
    ):
        raise ValueError("rendered_geometry_mismatch")
    hashes = {k: files[k]["content_sha256"] for k in ("POSCAR", "INCAR", "KPOINTS")}
    hashes["POTCAR"] = request["potcar_content_sha256"]
    plan = dict(kind="plan", particle_ids=ids, frame_ref=ref, render=rendered, input_sha256=hashes)
    if result is None:
        return plan
    if not isinstance(result, dict) or not isinstance(result.get("input_sha256"), dict):
        raise ValueError("result_input_hashes_required")
    if result.get("frame_ref") != ref:
        raise ValueError("result_frame_mismatch")
    for name, digest in hashes.items():
        if [v for k, v in result["input_sha256"].items() if PurePath(k).name == name] != [digest]:
            raise ValueError(f"input_binding_mismatch:{name}")
    if selected["type"] == "aimd":
        if (
            result["status"] != "ok"
            or result["trajectory_broken"] is not False
            or result["oszicar_steps"] != tags["NSW"]
            or result.get("blockers")
            or result["xdatcar_steps"] != tags["NSW"] // tags.get("NBLOCK", 1)
            or result.get("timestep_fs", tags["POTIM"]) != tags["POTIM"]
            or (
                int(result.get("conditions", {}).get("NBLOCK") or 1) != tags.get("NBLOCK", 1)
                and "conditions" in result
            )
            or not math.isfinite(result["temperature_last"])
            or result["temperature_last"] <= 0
        ):
            raise ValueError("incomplete_aimd_trajectory")
        segment = result.get("trajectory_segment_parameters")
        if segment is not None:
            stride = tags.get("NBLOCK", 1)
            expected = dict(
                format="vasp_xdatcar",
                first_native_step=stride,
                step_interval=stride,
                timestep_fs=tags["POTIM"],
                expected_last_step=result["xdatcar_steps"] * stride,
            )
            if (
                not isinstance(segment, dict)
                or any(segment.get(key) != value for key, value in expected.items())
                or segment.get("xdatcar_step_scale") not in {1, stride}
            ):
                raise ValueError("aimd_trajectory_segment_does_not_match_render")
        obs = dict(
            temperature_last_k=result["temperature_last"],
            trajectory_frames=result["xdatcar_steps"],
            timestep_fs=tags["POTIM"],
            segments=result.get("segments"),
            trajectory_segment_parameters=segment,
            ensemble_equilibration_verified=False,
            steps=tags["NSW"],
            workdir=result["workdir"],
        )
    else:
        profile = request["method_profile"]
        _check_periodic_flags(result)
        if (
            result["status"] != "accepted"
            or result["stage"] != "static"
            or result["blockers"]
            or result["method_profile"] != profile["profile_id"]
            or result["method_version"] != profile["version"]
            or result["summary"]["completed"] is not True
            or result["summary"]["error_markers"]
            or result["summary"].get("source_unchanged") is False
            or result["summary"].get("truncated") is True
            or result["summary"].get("energy_sigma0_ev", result["electronic"]["energy_sigma0_ev"])
            != result["electronic"]["energy_sigma0_ev"]
            or result["electronic"]["last_cycle_converged"] is not True
            or not _finite_number(result["electronic"]["energy_sigma0_ev"])
            or ("energy_sigma0_ev" in result["summary"] and not _finite_number(result["summary"]["energy_sigma0_ev"]))
        ):
            raise ValueError("unqualified_static_result")
        obs = dict(
            energy_sigma0_ev=result["electronic"]["energy_sigma0_ev"],
            method_profile=profile["profile_id"],
            method_version=profile["version"],
            outcar_sha256=result["summary"]["source_sha256"],
        )
    plan["observation"] = dict(kind="observation", frame_ref=ref, **obs)
    return plan


def bind_periodic_state(data, render, free_energy):
    """Use the mapped static state once in the open network."""
    from collections import Counter

    from ase.formula import Formula

    from .interface_handoff import select_snapshot

    request = dict(data)
    binding = request.pop("periodic_state")
    if not isinstance(binding, dict):
        raise ValueError("periodic_state_binding_required")
    _check_periodic_flags(binding)
    if "free_energy" in binding:
        return _bind_signed_state(request, binding)
    if (
        binding.get("reference_energy_kind", "e_0_energy") != "e_0_energy"
        or binding.get("reference_applied_corrections")
        or binding.get("applied_corrections")
        or not _finite_number(binding["reference_static_ev"])
    ):
        raise ValueError("periodic_reference_requires_uncorrected_electronic_energy")
    selection = dict(binding["selection"])
    settings = selection.pop("vasp")
    if selection.get("target") != "dft" or "md_analysis" in selection:
        raise ValueError("static_selection_from_same_md_required")
    md = request["md_analysis"]
    selected = select_snapshot(dict(selection, md_analysis=md))
    plan = periodic_plan(selected, settings, binding["assessment"], render)
    if issue := species_metric_issue(binding["assessment"]):
        raise ValueError(issue)
    obs = plan["observation"]
    name = binding["species"]
    species = dict(request["species"][name])
    state = dict(binding["state"])
    check_energy_flags(state)
    ids = binding["adsorbate_ids"]
    atoms = dict(zip(md["particle_ids"], md["symbols"], strict=True))
    if (
        not ids
        or not set(ids).isdisjoint(md["particle_ids"][i] for i in md["surface"])
        or len(set(ids)) != len(ids)
        or not set(ids) <= atoms.keys()
        or Counter(atoms[i] for i in ids) != Formula(species["formula"], strict=True).count()
        or state["net_formula"] != species["formula"]
        or not species["sites"]
        or state["state_id"] != name
        or type(state["imaginary_modes"]) is not int or state["imaginary_modes"] != 0
        or any(
            state[k] != species[k]
            for k in (
                "sites",
                "unit",
                "method_profile",
                "reference_state",
                "charge",
                "temperature_k",
            )
        )
        or state["temperature_k"] != md["temperature_k"]
        or any(state[k] != obs[k] for k in ("method_profile", "method_version"))
        or "g_ev" in species
        or "delta_static_ev" in state
        or "delta_g_ev" in state
    ):
        raise ValueError("periodic_species_or_reference_mismatch")
    evidence = state["evidence"]
    if (
        not isinstance(evidence, list)
        or not evidence
        or not binding["reference_evidence"]
        or not obs["outcar_sha256"]
        or not isinstance(state.get("trajectory"), dict)
    ):
        raise ValueError("static_reference_and_thermal_evidence_required")
    state.update(
        delta_static_ev=obs["energy_sigma0_ev"] - binding["reference_static_ev"],
        evidence=[*evidence, binding["reference_evidence"], obs["frame_ref"], obs["outcar_sha256"]],
    )
    receipt = free_energy(
        dict(
            states=[state],
            method_profile=state["method_profile"],
            temperature_k=state["temperature_k"],
            reference_stoichiometry={name: binding["reference_stoichiometry"]},
        )
    )
    if receipt["state_checks"][name] != {
        "identity": "graph_preserved",
        "element_balance": "balanced",
    }:
        raise ValueError("periodic_state_checks_incomplete")
    species["g_ev"] = receipt["rows"][0]["delta_g_ev"]
    request["species"] = {**request["species"], name: species}
    return request, dict(
        observation=obs,
        free_energy=receipt,
        reference=dict(
            energy_kind="e_0_energy",
            energy_ev=binding["reference_static_ev"],
            source=binding["reference_evidence"],
            system_ref=binding.get("system_ref"),
        ),
        adsorbate_ids=ids,
        particle_ids=plan["particle_ids"],
        selected_frame=selected["md_source"]["selected_frame"],
        input_sha256=plan["input_sha256"],
    )


def _check_che_origin(
    receipt: dict[str, object], che: object, references: set[str],
) -> None:
    """Compare reservoir origins, not a plotted condition with a sweep target."""
    from chem_compute_core.electrochemistry import (
        ElectrochemicalReservoirConvention,
        electrochemical_reservoir_corrections,
    )

    from .free_energy_profile import Reservoir
    from .kinetic_conditions import Conditions

    if "che_profile" not in receipt:
        return
    profile = receipt["che_profile"]
    if (not isinstance(profile, dict) or profile.get("basis") != "cumulative_from_common_reference"
            or profile.get("unit") != "eV" or not _finite_number(profile.get("temperature_k"))
            or profile["temperature_k"] != receipt["temperature_k"]
            or any(profile.get("reference_ref") != ref for ref in references)):
        raise ValueError("periodic_che_reference_mismatch")
    origin = Reservoir.model_validate(profile.get("reference"))
    if che is None:
        return
    target = Conditions.model_validate(che)
    if (target.temperature_k != receipt["temperature_k"] or target.reference_ref != profile["reference_ref"]
            or target.ph_reference != origin.ph):
        raise ValueError("periodic_che_reference_mismatch")
    # SHE and RHE may name the same physical potential. Check each carrier
    # separately: cancellation for a paired transfer is not enough for a split step.
    electron, _ = electrochemical_reservoir_corrections(
        convention=ElectrochemicalReservoirConvention(
            potential_scale=target.convention.potential_reference_scale,
            potential_reference_scale=origin.scale,
        ),
        electrons_consumed=1, protons_consumed=0, temperature_k=target.temperature_k,
        potential_v=target.potential_reference_v, potential_reference_v=origin.potential_v,
        ph=target.ph_reference, ph_reference=origin.ph,
    )
    if abs(electron) > 1e-12:
        raise ValueError("periodic_che_reference_mismatch")


def _inherit_periodic_context(
    request: dict[str, object], states: Mapping[str, dict[str, object]], receipt: dict[str, object],
) -> None:
    """Apply a user-declared common context, not model parameters or plotted CHE values."""
    from .open_kinetics import Context

    first = next(iter(states.values()))
    common = {key: first[key] for key in Context.model_fields}

    def apply(entry: dict[str, object]) -> dict[str, object]:
        if any(key in entry and not same_evidence_value(entry[key], value) for key, value in common.items()):
            raise ValueError("periodic_species_or_reference_mismatch")
        return {**common, **entry}

    for state in states.values():
        apply(state)
    species, steps = request["species"], request["steps"]
    if request.get("model") != "open" or not isinstance(species, dict) or not isinstance(steps, list):
        raise ValueError("shared_periodic_context_requires_open_network")
    request["species"] = {name: apply(record) for name, record in species.items()}
    request["steps"] = [apply(step) for step in steps]
    che = request.get("che")
    if isinstance(che, dict):
        che = {"temperature_k": common["temperature_k"], **che}
        profile = receipt.get("che_profile")
        if isinstance(profile, dict):
            origin = profile["reference"]
            che.setdefault("reference_ref", profile["reference_ref"])
            che.setdefault("ph_reference", origin["ph"])
            # An explicit pair may already represent this origin in another
            # scale. Never combine half of it with a different receipt scale.
            convention = che.get("convention")
            if (isinstance(convention, dict) and "potential_reference_scale" not in convention
                    and "potential_reference_v" not in che):
                che["convention"] = dict(convention, potential_reference_scale=origin["scale"])
                che["potential_reference_v"] = origin["potential_v"]
        request["che"] = che


def _bind_signed_state(
    request: dict[str, object], binding: dict[str, object]
) -> tuple[dict[str, object], dict[str, object]]:
    """Reuse corrected adsorption states without applying their references twice."""
    from .free_energy_checks import check_energy_context, signed_energy_kind

    subset = "selected_species" in binding
    selector = "selected_species" if subset else "species"
    if set(binding) != {selector, "system_ref", "free_energy"}:
        raise ValueError("provide_one_periodic_energy_source")
    receipt = binding["free_energy"]
    selected = binding[selector]
    if subset and not isinstance(selected, list):
        raise ValueError("periodic_selection_requires_list")
    names = [selected] if isinstance(selected, str) else selected
    if (not isinstance(receipt, dict) or not isinstance(names, list) or not names
            or not all(isinstance(name, str) and name.strip() == name and name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("periodic_free_energy_receipt_required")
    states = review_periodic(receipt).get("states")
    if not isinstance(states, dict) or not set(names) <= states.keys() or (not subset and set(states) != set(names)):
        if isinstance(selected, str):
            raise ValueError("single_matching_periodic_state_required")
        raise ValueError("periodic_state_set_mismatch")
    network = request["species"]
    if not isinstance(network, dict):
        raise ValueError("periodic_species_or_reference_mismatch")
    if network.keys() & receipt.get("unavailable_states", {}).keys():
        raise ValueError("unavailable_periodic_species_in_network")
    if subset:
        # Keep the original signed receipt intact. Omitted alternatives may
        # not re-enter this network as hand-entered species of the same name.
        if (states.keys() - set(names)) & network.keys():
            raise ValueError("unselected_periodic_species_in_network")
        states = {name: states[name] for name in names}
    request = dict(request)
    inherit = request.pop("inherit_periodic_context", False)
    if type(inherit) is not bool:
        raise ValueError("inherit_periodic_context_requires_boolean")
    if inherit:
        _inherit_periodic_context(request, states, receipt)
        network = request["species"]
        if not isinstance(network, dict):
            raise ValueError("periodic_species_or_reference_mismatch")
    sweep = request.get("condition_sweep", {})
    if "potential_response" in request or not isinstance(sweep, dict) or sweep.get("temperatures"):
        raise ValueError("periodic_free_energy_override")
    resolved = dict(network)
    for name in names:
        row = states[name]
        if signed_energy_kind(row) == "electronic":
            raise ValueError("free_energy_requires_gibbs_basis")
        if (
            not isinstance(binding["system_ref"], str) or not binding["system_ref"].strip()
            or binding["system_ref"] != row.get("system_ref")
            or not row.get("static_sources") or "trajectory" not in row
            or not row.get("net_formula") or type(row.get("charge")) is not int
            or type(row.get("imaginary_modes")) is not int or row["imaginary_modes"] != 0
            or not isinstance(row.get("sites"), dict) or not row["sites"]
            or any(type(v) is not int for v in row["sites"].values())
        ):
            raise ValueError("periodic_species_or_reference_mismatch")
        fields = ("sites", "unit", "method_profile", "reference_state", "charge", "temperature_k")
        identity = dict(formula=row["net_formula"], **{k: row[k] for k in fields})
        species = network.get(name)
        if name not in network and isinstance(selected, list):
            # Explicit opt-in: use the checked surface record, never infer a
            # reservoir, site inventory, initial coverage or barrier from it.
            species = dict(identity, evidence=row["evidence"][0])
        if not isinstance(species, dict):
            raise ValueError("periodic_species_or_reference_mismatch")
        if "g_ev" in species:
            raise ValueError("periodic_free_energy_override")
        if any(not same_evidence_value(species.get(k), v) for k, v in identity.items()):
            raise ValueError("periodic_species_or_reference_mismatch")
        resolved[name] = dict(species, g_ev=row["delta_g_ev"])
    check_energy_context(states.values())
    _check_che_origin(receipt, request.get("che"), {row["reference_state"] for row in states.values()})
    return dict(request, species=resolved), dict(
        species=selected, system_ref=binding["system_ref"], free_energy=receipt,
        scientific_qualification_passed=False,
    )


def _finite_number(value: object) -> TypeGuard[float]:
    """Reject JSON booleans, non-finite values and integers too large for float."""
    return (type(value) is int or type(value) is float) and -float_info.max <= value <= float_info.max


def _require_neb_numbers(*values: object) -> None:
    """Raw JSON evidence reaches this consumer before the typed open network."""
    if not all(map(_finite_number, values)):
        raise ValueError("invalid_neb_numeric_evidence")


def _outcar_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _valid_neb_frequencies(state: Mapping[str, object], transition: bool) -> bool:
    excluded = state.get("excluded_imaginary_mode_indices")
    zpe = state.get("zero_point_energy_ev")
    if (
        not _outcar_digest(state.get("outcar_sha256"))
        or not _finite_number(zpe) or zpe < 0
        or not isinstance(excluded, list)
        or len(excluded) != int(transition)
        or any(type(idx) is not int or idx < 1 for idx in excluded)
    ):
        return False
    # Compact historical receipts omit the full spectrum. When supplied,
    # match VASP's one-based ordering and the exact omitted saddle mode.
    if "modes" not in state:
        return True
    modes = state["modes"]
    if not isinstance(modes, list) or not modes:
        return False
    imaginary = []
    real_energies = []
    numeric = any(isinstance(m, dict) and ("energy_ev" in m or "cm1" in m) for m in modes)
    for index, mode in enumerate(modes, 1):
        if (
            not isinstance(mode, dict)
            or energy_evidence_issue(mode) is not None
            or type(mode.get("index")) is not int
            or mode["index"] != index
            or type(mode.get("imaginary")) is not bool
        ):
            return False
        if mode["imaginary"]:
            imaginary.append(index)
        if numeric:
            from scipy.constants import c, electron_volt, h

            # Match the wavenumber/meV rounding used by evaluate_outcar_spectrum.
            energy = mode.get("energy_ev")
            wavenumber = mode.get("cm1")
            if (
                not _finite_number(energy) or energy <= 0 or not _finite_number(wavenumber) or wavenumber == 0
                or not math.isclose(
                    abs(wavenumber) * 100 * c * h / electron_volt,
                    energy, abs_tol=5e-5, rel_tol=1e-5,
                )
            ):
                return False
            if not mode["imaginary"]:
                real_energies.append(energy)
    # The producer passes these printed energies (excluding the saddle mode)
    # to HarmonicThermo. Do not re-round the wavenumber column here.
    if numeric and (not real_energies or not math.isclose(
        sum(real_energies) * 0.5, zpe, abs_tol=1e-9, rel_tol=1e-9,
    )):
        return False
    return imaginary == excluded


def _neb_gate_open(report: Mapping[str, object]) -> bool:
    gate = report.get("gate")
    return (
        isinstance(gate, dict)
        and gate.get("status") == "pass"
        and not gate.get("blockers")
        and not report.get("blockers")
        and report.get("qualification_ceiling") == "internal_review_candidate"
    )


def _check_neb_source(report: Mapping[str, object]) -> None:
    """Recheck the VASP electronic receipt before consuming the appended thermal data."""
    from .lattice_kmc_model import digest

    if "content_sha256" in report or report.get("contract_version") == "chem_compute_vasp.neb_barrier_qualification.v1":
        # These three MCP extensions are added after the qualification is issued.
        excluded = {"qualification_id", "content_sha256", "ts_frequency_input", "harmonic_barriers", "endpoint_comparison"}
        checksum = report.get("content_sha256")
        if (
            not _outcar_digest(checksum)
            or report.get("qualification_id") != f"vasp-neb-barrier-qualification.{checksum}"
            or digest({k: v for k, v in report.items() if k not in excluded}) != checksum
        ):
            raise ValueError("neb_qualification_identity_mismatch")
    if "energy_convention" in report and report["energy_convention"] not in ("toten", "sigma_to_zero"):
        raise ValueError("neb_energy_convention_invalid")
    _check_periodic_flags(report)
    harmonic = report.get("harmonic_barriers")
    if not isinstance(harmonic, dict):
        raise ValueError("harmonic_correction_unavailable:initial_transition_final_frequencies_required")
    if harmonic.get("status") != "review" or harmonic.get("blockers"):
        reason = harmonic.get("blockers") or harmonic.get("reason", "missing")
        raise ValueError(f"harmonic_correction_unavailable:{reason}")
    if not isinstance(report.get("endpoint_comparison"), dict):
        raise ValueError("endpoint_review_failed:initial_final_free_energy_comparison_required")


def _check_neb_extensions(h: Mapping[str, object], comparison: Mapping[str, object]) -> bool:
    """Thermal and endpoint data are appended outside the producer digest."""
    _check_periodic_flags(h)
    _check_periodic_flags(comparison)
    for record in (h.get("direction"), comparison.get("tst")):
        if record is not None:
            _check_periodic_flags(record)
    mode = h.get("direction")
    rates = comparison.get("tst") or {}
    if (
        not isinstance(rates, dict)
        or mode != rates.get("direction")
        or rates.get("mode_direction_verified", False) is not (mode is not None)
        or (mode is not None and (not isinstance(mode, dict) or mode.get("status") != "review"))
    ):
        raise ValueError("inconsistent_neb_mode_direction")
    if not isinstance(mode, dict) or mode.get("downhill_relaxations_verified") is not True:
        return False
    downhill = mode.get("downhill")
    if not isinstance(downhill, dict) or downhill.keys() != {"forward", "reverse"}:
        raise ValueError("neb_downhill_receipt_missing_directions")
    digests = set()
    for side in downhill.values():
        _check_periodic_flags(side)
        if side.get("status") != "review" or not side.get("segments"):
            raise ValueError("neb_downhill_receipt_missing_directions")
        for segment in side["segments"]:
            _check_periodic_flags(segment)
            digest = segment.get("outcar_sha256")
            if not _outcar_digest(digest) or digest in digests:
                raise ValueError("neb_downhill_receipt_source_mismatch")
            digests.add(digest)
    return True


def _neb_context_issue(
    source: Mapping[str, object], temperature: object, *, harmonic_quantity: bool = False,
) -> str | None:
    """An optional alternate barrier must corroborate the explicit eV field, not replace it."""
    if "temperature_k" in source and (
        not _finite_number(source["temperature_k"]) or source["temperature_k"] != temperature
    ):
        return "temperature_k_mismatch"
    # An electronic label is normal on the underlying static NEB report,
    # not on the thermal quantity used for an Eyring rate.
    if harmonic_quantity and source.get("energy_kind", "gibbs") != "gibbs":
        return "harmonic_free_energy_requires_gibbs_basis"
    units = [source[key] for key in ("unit", "energy_unit") if key in source]
    kj = "harmonic_free_energy_barrier_kj_mol"
    if kj in source:
        from .bridge_thermochemistry import EV_TO_KJ_MOL

        ev, molar = source.get("harmonic_free_energy_barrier_ev"), source[kj]
        if not (_finite_number(ev) and _finite_number(molar)
                and math.isclose(ev, molar / EV_TO_KJ_MOL, rel_tol=0, abs_tol=1e-9)):
            return "barrier_conversion_mismatch"
    if any(unit != "eV" and not (unit == "kJ/mol" and kj in source) for unit in units):
        return "energy_unit_mismatch"
    return None


def _neb_primary_context(report: Mapping[str, object], harmonic: dict[str, object]) -> None:
    temperature = harmonic["temperature_k"]
    for name, source in (("report", report), ("harmonic", harmonic),
                         ("endpoint", report.get("endpoint_comparison")),
                         ("forward", harmonic.get("forward")), ("reverse", harmonic.get("reverse"))):
        if isinstance(source, Mapping) and (issue := _neb_context_issue(
            source, temperature, harmonic_quantity=name in ("harmonic", "forward", "reverse"),
        )):
            raise ValueError(f"neb_reference_source_invalid:{temperature}:{name}:{issue}")
    states = harmonic.get("states")
    if isinstance(states, dict):
        for name, state in states.items():
            if isinstance(state, dict) and (issue := _neb_context_issue(state, temperature)):
                raise ValueError(f"neb_reference_source_invalid:{temperature}:{name}:{issue}")


def _temperature_issue(
    row: dict[str, object], parts: dict[str, dict[str, object]], *, context_only: bool = False,
) -> str | None:
    """Local failures in an auxiliary temperature must not supply rate constants."""
    for name, source in (("row", row), *parts.items(), ("forward", row.get("forward")),
                         ("reverse", row.get("reverse"))):
        if isinstance(source, dict):
            issue = None if context_only else energy_evidence_issue(source)
            issue = issue or _neb_context_issue(
                source, row["temperature_k"], harmonic_quantity=name in ("row", "forward", "reverse"),
            )
            if issue:
                return f"neb_temperature_source_invalid:{name}:{issue}"
        # A partial secondary row must not abort unrelated temperatures or
        # inherit the primary correction. Keep the exact missing term visible.
        required: tuple[str, ...]
        if name in ("forward", "reverse"):
            required = ("harmonic_free_energy_barrier_ev", "delta_vibrational_internal_energy_ev",
                        "delta_entropy_ev_per_k")
        elif name == "row":
            required = ("reaction_harmonic_free_energy_ev",)
        else:
            required = ("zero_point_energy_ev", "vibrational_internal_energy_ev", "vibrational_entropy_ev_per_k",
                        "frequency_correction_ev")
        for field in required:
            if not isinstance(source, dict) or not _finite_number(source.get(field)):
                return f"neb_temperature_source_invalid:{name}:missing_or_invalid:{field}"
    return None


_NEB_PATH_FIELDS = ("image_ids", "absolute_energies_ev", "relative_energies_ev", "reaction_coordinates_angstrom")


def _check_neb_image_path(report: Mapping[str, object]) -> bool:
    """Reconstruct the producer's discrete maximum when path data are present."""
    transition = report.get("transition_image_id")
    if not isinstance(transition, str) or not transition.strip():
        raise ValueError("neb_transition_image_id_required")
    if not any(k in report for k in _NEB_PATH_FIELDS):
        return False  # Compact historical receipts carry only the directional barriers.
    images = report.get("image_ids")
    if (
        not isinstance(images, (list, tuple)) or len(images) < 3
        or any(not isinstance(i, str) or not i.strip() or i.strip() != i for i in images)
        or len(set(images)) != len(images) or transition not in images[1:-1]
        or (all(i.isdecimal() for i in images)
            and any(int(right) != int(left) + 1 for left, right in pairwise(images)))
    ):
        raise ValueError("neb_image_path_identity_mismatch")
    if "reaction_coordinates_angstrom" in report:
        coordinates = report["reaction_coordinates_angstrom"]
        if (
            not isinstance(coordinates, (list, tuple)) or len(coordinates) != len(images)
            or not all(map(_finite_number, coordinates)) or coordinates[0] != 0
            or any(b <= a for a, b in pairwise(coordinates))
        ):
            raise ValueError("neb_reaction_coordinate_invalid")
    reference = None
    for key in ("absolute_energies_ev", "relative_energies_ev"):
        if key not in report:
            continue
        values = report[key]
        if not isinstance(values, (list, tuple)) or len(values) != len(images):
            raise ValueError("neb_image_path_length_mismatch")
        forward, reverse = report.get("forward_barrier_ev"), report.get("reverse_barrier_ev")
        if not _finite_number(forward) or not _finite_number(reverse):
            raise ValueError("invalid_neb_numeric_evidence")
        _require_neb_numbers(*values)
        peak = max(range(len(images)), key=values.__getitem__)
        relative = [v - values[0] for v in values]
        if (
            images[peak] != transition
            or (key == "relative_energies_ev" and abs(values[0]) > 1e-9)
            or not math.isclose(relative[peak], forward, rel_tol=0, abs_tol=1e-9)
            or not math.isclose(
                values[peak] - values[-1], reverse, rel_tol=0, abs_tol=1e-9
            )
            or (reference is not None and any(
                not math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
                for a, b in zip(reference, relative, strict=True)
            ))
        ):
            raise ValueError("neb_discrete_energy_path_mismatch")
        reference = relative
    return reference is not None


def _check_projection_record(row: Mapping[str, object], force: float) -> None:
    """Recheck the latest OSZICAR row and ranked active atoms, not earlier iterations."""
    history = row.get("history")
    if not isinstance(history, list) or not history or not isinstance(history[-1], dict):
        raise ValueError("neb_band_history_missing")
    final = history[-1]
    _check_periodic_flags(final)
    if type(final.get("step")) is not int or any(
        not _finite_number(final.get(k)) or final[k] != row[k] for k in ("step", "energy_ev", "optimizer_max_ev_per_ang")
    ):
        raise ValueError("neb_band_history_mismatch")
    atoms = row.get("atoms")
    if not isinstance(atoms, list) or not atoms:
        raise ValueError("neb_band_projection_unverified")
    used: set[int] = set()
    previous = math.inf
    for atom in atoms:
        if not isinstance(atom, dict):
            raise ValueError("neb_band_projection_unverified")
        index, projected = atom.get("atom_1based"), atom.get("projected_ev_per_ang")
        if (type(index) is not int or index < 1 or index in used
                or not _finite_number(projected) or not 0 <= projected <= previous):
            raise ValueError("neb_band_projection_unverified")
        # Same comparison as the standard NEB optimizer reconstruction.
        if not used and not math.isclose(projected, force, abs_tol=5e-5):
            raise ValueError("neb_band_projection_mismatch")
        previous = projected
        used.add(index)


def _check_band_diagnostics(
    band: object, images: list[str], report: Mapping[str, object],
) -> int:
    """Cross-check the standard NEB projection against the same internal TOTEN frames."""
    if not isinstance(band, dict) or band.get("status") != "ok":
        raise ValueError("neb_band_incomplete")
    _check_periodic_flags(band)
    step, rows = band.get("common_step"), band.get("images")
    energies = report.get("absolute_energies_ev")
    if (not images or report.get("energy_convention") != "toten"
            or not isinstance(energies, (list, tuple)) or not isinstance(rows, list)
            or len(rows) != len(images) or type(step) is not int or step <= 0):
        raise ValueError("neb_band_unmatched_path_or_step")
    peak = 0.0
    for i, (name, row) in enumerate(zip(images, rows, strict=True), 1):
        _check_periodic_flags(row)
        if row.get("image_id") != name or type(row.get("step")) is not int or row["step"] != step:
            raise ValueError("neb_band_unmatched_path_or_step")
        # Same OSZICAR rounding allowance as neb_band_reader. A sigma-to-zero
        # path cannot be aligned by equating these values to its energies.
        value = row.get("energy_ev")
        if not _finite_number(value) or abs(value - energies[i]) > max(6e-6, abs(value) * 6e-8):
            raise ValueError("neb_band_toten_mismatch")
        force = row.get("optimizer_max_ev_per_ang")
        if (row.get("projection_status") != "verified_against_optimizer_max" or row.get("error")
                or not _finite_number(force) or force < 0):
            raise ValueError("neb_band_projection_unverified")
        _check_projection_record(row, force)
        peak = max(peak, force)
    limit, observed, ratio = (band.get(k) for k in (
        "threshold_ev_per_ang", "max_optimizer_force_ev_per_ang", "force_ratio",
    ))
    if (not _finite_number(limit) or limit <= 0 or peak >= limit
            or not _finite_number(observed) or observed != peak or not _finite_number(ratio)
            or not 0 <= ratio < 1 or not math.isclose(peak / limit, ratio, rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError("neb_band_force_not_confirmed")
    return step


def _neb_path_review(report: Mapping[str, object], binding: Mapping[str, object]) -> dict[str, object]:
    """Contradictory path evidence vetoes reuse, missing historical detail stays unknown."""
    if report.get("path_converged", True) is not True or any(report.get(k) for k in (
        "missing_images", "missing_image_dirs", "unexpected_image_dirs", "missing_poscar_images",
        "retry_internal_images",
    )):
        raise ValueError("neb_path_incomplete_or_unconverged")
    for key in ("maximum_tangent_force_ev_per_ang", "maximum_observed_cartesian_force_ev_per_ang"):
        value = report.get(key)
        if key in report and (not _finite_number(value) or value < 0):
            raise ValueError(f"neb_force_unavailable:{key}")
    ids = report.get("image_ids")
    internal = list(ids[1:-1]) if isinstance(ids, (list, tuple)) else []
    if "tangent_forces_ev_per_ang" in report:
        forces = report["tangent_forces_ev_per_ang"]
        if (not internal or not isinstance(forces, (list, tuple)) or len(forces) != len(internal) + 2
                or not all(map(_finite_number, forces))):
            raise ValueError("neb_tangent_forces_incomplete")
        maximum = max(map(abs, forces[1:-1]))
        if report.get("maximum_tangent_force_ev_per_ang", maximum) != maximum:
            raise ValueError("neb_tangent_force_mismatch")
    steps = []
    if "image_observations" in report:
        observations = report["image_observations"]
        if not internal or not isinstance(observations, dict) or observations.keys() != set(internal):
            raise ValueError("neb_image_observations_incomplete")
        energies = report.get("absolute_energies_ev")
        for index, image in enumerate(internal, 1):
            row = observations[image]
            _check_periodic_flags(row)
            steps.append(row.get("final_ionic_step"))
            if row.get("image_id", image) != image:
                raise ValueError("neb_image_path_identity_mismatch")
            for key in ("max_force_ev_per_ang", "active_max_force_ev_per_ang"):
                if key in row and (not _finite_number(row[key]) or row[key] < 0):
                    raise ValueError(f"neb_force_unavailable:{key}")
            if "final_toten_ev" in row and report.get("energy_convention") == "toten":
                value = row["final_toten_ev"]
                if (not _finite_number(value) or not isinstance(energies, (list, tuple))
                        or not math.isclose(value, energies[index], rel_tol=6e-8, abs_tol=6e-6)):
                    raise ValueError("neb_image_toten_mismatch")
    if "image_steps" in report:
        supplied = report["image_steps"]
        if not internal or not isinstance(supplied, (list, tuple)) or len(supplied) != len(internal):
            raise ValueError("neb_internal_step_mismatch")
        steps.extend(supplied)
    if "band_diagnostics" in report and "band_diagnostics" in binding:
        raise ValueError("duplicate_neb_band_diagnostics")
    supplied_band = "band_diagnostics" in report or "band_diagnostics" in binding
    band = binding.get("band_diagnostics", report.get("band_diagnostics"))
    if supplied_band:
        steps.append(_check_band_diagnostics(band, internal, report))
    if steps and any(type(step) is not int or step <= 0 or step != steps[0] for step in steps):
        raise ValueError("neb_internal_step_mismatch")
    return {
        "common_internal_step": steps[0] if steps else None,
        "optimizer_projection_checked": supplied_band,
        "optimizer_max_ev_per_ang": band["max_optimizer_force_ev_per_ang"] if isinstance(band, dict) else None,
        "optimizer_threshold_ev_per_ang": band["threshold_ev_per_ang"] if isinstance(band, dict) else None,
        "maximum_tangent_force_ev_per_ang": report.get("maximum_tangent_force_ev_per_ang"),
        "maximum_observed_cartesian_force_ev_per_ang": report.get("maximum_observed_cartesian_force_ev_per_ang"),
    }


def _checked_neb_barriers(r: Mapping[str, object]) -> tuple[list[float], bool]:
    """Recompute the same two thermal barriers for review and for rate construction."""
    h = r["harmonic_barriers"]
    comparison = r["endpoint_comparison"]
    if not isinstance(h, dict) or not isinstance(comparison, dict):
        raise ValueError("invalid_neb_frequency_evidence")
    _neb_primary_context(r, h)
    downhill_verified = _check_neb_extensions(h, comparison)
    _require_neb_numbers(h["temperature_k"], h["reaction_harmonic_free_energy_ev"],
                         comparison["reaction_free_energy_ev"], comparison["closure_error_ev"])
    if h["transition_image_id"] != r["transition_image_id"]:
        raise ValueError("neb_context_or_direction_mismatch")
    states = h["states"]
    for name in ("initial", "transition", "final"):
        s = states[name]
        _check_periodic_flags(s)
        _require_neb_numbers(s["temperature_k"], s["zero_point_energy_ev"], s["frequency_correction_ev"])
        if (
            s["status"] != "computed"
            or s["temperature_k"] != h["temperature_k"]
            or s["includes_zero_point_energy"] is not True
            or not _valid_neb_frequencies(s, name == "transition")
        ):
            raise ValueError("invalid_neb_frequency_evidence")
    barriers = []
    thermal = any(
        key in h[side]
        for side in ("forward", "reverse")
        for key in ("delta_vibrational_energy_ev", "delta_entropy_ev_per_k", "closure_error_ev")
    )
    for source_direction, name in (("forward", "initial"), ("reverse", "final")):
        el = r[source_direction + "_barrier_ev"]
        if not _finite_number(el):
            raise ValueError("invalid_neb_numeric_evidence")
        terms = h[source_direction]
        _check_periodic_flags(terms)
        _require_neb_numbers(
            terms["electronic_barrier_ev"], terms["zero_point_corrected_barrier_ev"],
            terms["harmonic_free_energy_barrier_ev"],
        )
        if thermal:
            ts, endpoint = states["transition"], states[name]
            _require_neb_numbers(
                ts["vibrational_internal_energy_ev"], endpoint["vibrational_internal_energy_ev"],
                ts["vibrational_entropy_ev_per_k"], endpoint["vibrational_entropy_ev_per_k"],
                terms["delta_vibrational_energy_ev"], terms["delta_entropy_ev_per_k"],
                terms["closure_error_ev"],
            )
            du = (
                ts["vibrational_internal_energy_ev"]
                - endpoint["vibrational_internal_energy_ev"]
            )
            ds = ts["vibrational_entropy_ev_per_k"] - endpoint["vibrational_entropy_ev_per_k"]
            error = (
                du
                - h["temperature_k"] * ds
                - (ts["frequency_correction_ev"] - endpoint["frequency_correction_ev"])
            )
            if not all(
                math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
                for a, b in (
                    (du, terms["delta_vibrational_energy_ev"]),
                    (
                        ds * h["temperature_k"],
                        terms["delta_entropy_ev_per_k"] * h["temperature_k"],
                    ),
                    (error, 0.0),
                    (error, terms["closure_error_ev"]),
                )
            ):
                raise ValueError("inconsistent_neb_thermal_closure")
        if el != terms["electronic_barrier_ev"]:
            raise ValueError("electronic_barrier_mismatch")
        if el < 0:
            raise ValueError("neb_discrete_energy_path_mismatch")
        for key, field in (
            ("zero_point_energy_ev", "zero_point_corrected_barrier_ev"),
            ("frequency_correction_ev", "harmonic_free_energy_barrier_ev"),
        ):
            if not math.isclose(
                el + states["transition"][key] - states[name][key],
                terms[field],
                rel_tol=0,
                abs_tol=1e-9,
            ):
                raise ValueError("neb_thermal_terms_inconsistent")
        barriers.append(terms["harmonic_free_energy_barrier_ev"])
    if any(not math.isfinite(barrier) or barrier < 0 for barrier in barriers):
        raise ValueError("neb_requires_nonnegative_directional_free_energy_barriers")
    delta = barriers[0] - barriers[1]
    if "relative_energies_ev" in comparison:
        profile = comparison["relative_energies_ev"]
        expected = [0.0, barriers[0], comparison["reaction_free_energy_ev"]]
        if not isinstance(profile, (list, tuple)) or len(profile) != 3 or any(
            not _finite_number(value) or not math.isclose(value, goal, rel_tol=0, abs_tol=1e-9)
            for value, goal in zip(profile, expected, strict=True)
        ):
            raise ValueError("inconsistent_neb_harmonic_profile")
    if not math.isclose(delta, h["reaction_harmonic_free_energy_ev"], rel_tol=0, abs_tol=1e-9) or not math.isclose(
        delta - comparison["reaction_free_energy_ev"], comparison["closure_error_ev"], rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("network_neb_free_energy_mismatch")
    tst = comparison.get("tst")
    if tst is not None:
        from scipy.constants import Boltzmann, Planck, elementary_charge

        _require_neb_numbers(tst["transmission_coefficient"])
        if (
            tst["status"] != "review"
            or tst["scope"] != "unimolecular_harmonic"
            or tst["transmission_coefficient"] != 1.0
            or tst.get("temperature_k", h["temperature_k"]) != h["temperature_k"]
        ):
            raise ValueError("unverified_neb_tst")
        kt = Boltzmann * h["temperature_k"]
        for side, barrier in zip(("forward", "reverse"), barriers, strict=True):
            _require_neb_numbers(tst[side + "_log_s_inv"], tst[side + "_s_inv"])
            log_rate = math.log(kt / Planck) - barrier * elementary_charge / kt
            if not math.isclose(
                log_rate, tst[side + "_log_s_inv"], rel_tol=0, abs_tol=1e-9
            ) or not math.isclose(
                math.exp(log_rate), tst[side + "_s_inv"], rel_tol=1e-9, abs_tol=0
            ):
                raise ValueError("inconsistent_neb_tst_direction_or_thermal_shift")
    return barriers, downhill_verified


def bind_neb(data):
    """Import thermal barriers in the network direction after checking source closure."""
    from .bridge_thermochemistry import (
        EV_TO_KJ_MOL,
        checked_enthalpy,
        checked_gibbs_entropy,
        directional_enthalpy,
    )

    steps = []
    evidence = {}
    used_qualifications = set()
    shared_enthalpies = {}
    for original in data["steps"]:
        row = dict(original)
        steps.append(row)
        if "neb" not in row:
            continue
        binding = row.pop("neb")
        _check_periodic_flags(binding)
        r = binding["report"]
        # Use the same transition ID as the typed kinetic network so its
        # normalized rate can always be joined to this receipt.
        if not isinstance(row.get("ts"), str) or not row["ts"].strip():
            raise ValueError("periodic_channel_requires_transition_state_id")
        row["ts"] = row["ts"].strip()
        qualification = r["qualification_id"]
        if not isinstance(qualification, str) or not qualification.strip():
            raise ValueError("periodic_channel_requires_qualification_id")
        qualification = qualification.strip()
        if qualification in used_qualifications:
            raise ValueError("periodic_qualification_already_bound_to_channel")
        used_qualifications.add(qualification)
        if not _neb_gate_open(r):
            raise ValueError("neb_not_reviewable")
        _check_neb_source(r)
        path_checked = _check_neb_image_path(r)
        path_review = _neb_path_review(r, binding)
        h = r["harmonic_barriers"]
        comparison = r["endpoint_comparison"]
        verify_downhill = binding.get("require_verified_downhill", False)
        if type(verify_downhill) is not bool:
            raise ValueError("require_verified_downhill_must_be_boolean")
        if comparison["status"] != "review" or comparison.get("blockers"):
            raise ValueError("endpoint_review_failed:" + str(comparison.get("blockers")))
        tolerance = binding.get("tolerance_ev")
        if not _finite_number(tolerance) or tolerance <= 0:
            raise ValueError("neb_tolerance_requires_positive_finite_eV")
        a, b = binding["initial"], binding["final"]
        species = data["species"]
        _require_neb_numbers(
            r["reaction_energy_ev"], h["temperature_k"], h["reaction_harmonic_free_energy_ev"],
            comparison["reaction_free_energy_ev"], comparison["closure_error_ev"],
            species[a]["g_ev"], species[b]["g_ev"], row["temperature_k"],
        )
        direction = binding.get("direction", "forward")
        if direction not in ("forward", "reverse"):
            raise ValueError("neb_direction_must_be_forward_or_reverse")
        reactant, product = (a, b) if direction == "forward" else (b, a)
        if (
            "forward_barrier_ev" in row
            or any(not isinstance(v, str) or not v.strip()
                   for v in (row["reference_state"], row["method_profile"], binding["method_version"]))
            or a == b
            or not data["species"][a]["sites"]
            or data["species"][a]["sites"] != data["species"][b]["sites"]
            or row["reactants"] != {reactant: 1}
            or row["products"] != {product: 1}
            or binding["reference_state"] != row["reference_state"]
            or r["method_profile"]["profile_id"] != row["method_profile"]
            or r["method_profile"]["profile_version"] != binding["method_version"]
            or h["temperature_k"] != row["temperature_k"]
            or h["temperature_k"] <= 0
            or h["transition_image_id"] != r["transition_image_id"]
            or comparison["constant_potential_barrier"] is not False
        ):
            raise ValueError("neb_context_or_direction_mismatch")
        states = h["states"]
        barriers, downhill_verified = _checked_neb_barriers(r)
        if verify_downhill and not downhill_verified:
            raise ValueError("neb_downhill_handoffs_not_verified")
        delta = barriers[0] - barriers[1]
        network_delta = species[product]["g_ev"] - species[reactant]["g_ev"]
        source_delta = delta if direction == "forward" else -delta
        closure = delta - comparison["reaction_free_energy_ev"]
        if (
            not math.isclose(
                r["reaction_energy_ev"],
                r["forward_barrier_ev"] - r["reverse_barrier_ev"],
                rel_tol=0,
                abs_tol=1e-9,
            )
            or abs(closure) > tolerance
            or abs(comparison["closure_error_ev"]) > tolerance
            or not math.isclose(source_delta, network_delta, rel_tol=0, abs_tol=tolerance)
        ):
            raise ValueError("network_neb_free_energy_mismatch")
        row["forward_barrier_ev"] = barriers[0 if direction == "forward" else 1]
        tst = comparison.get("tst")
        evidence[row["ts"]] = dict(
            status="review",
            qualification_id=qualification,
            transition_image_id=r["transition_image_id"],
            energy_convention=r.get("energy_convention"),
            electronic_path_checked=path_checked,
            path_review=path_review,
            upstream_tst=tst,
            forward=h["forward"],
            reverse=h["reverse"],
            constant_potential_barrier=False,
            downhill_relaxations_verified=downhill_verified,
            frequency_sha256={name: state["outcar_sha256"] for name, state in states.items()},
            excluded_imaginary_mode_index=states["transition"]["excluded_imaginary_mode_indices"][0],
            full_frequency_modes_checked=all(
                "modes" in states[k] for k in ("initial", "transition", "final")
            ),
            zero_point_from_modes_checked=all(
                bool(states[k].get("modes")) and "energy_ev" in states[k]["modes"][0]
                for k in ("initial", "transition", "final")
            ),
            reference_state_source="caller",
            closure_error_ev=comparison["closure_error_ev"],
            tolerance_ev=tolerance,
            network_forward_source_direction=direction,
            source_endpoint_species=dict(initial=a, final=b),
            network_reaction_ev=network_delta,
            # MKM retains the source forward barrier and closes the reverse
            # barrier against the actual network minima in the chosen direction.
            reverse_barrier_adjustment_ev=source_delta - network_delta,
        )
        if "temperature_rows" in h:
            evidence[row["ts"]]["thermal_grid"] = _neb_thermal_grid(r, h, states, direction)
        producer_enthalpy = h.get("enthalpy_evidence")
        if (
            producer_enthalpy is not None
            and "enthalpy_evidence" in binding
            and producer_enthalpy != binding["enthalpy_evidence"]
        ):
            raise ValueError("conflicting_periodic_enthalpy_sources")
        independent = binding.get("gibbs_entropy_evidence")
        supplied = binding.get("enthalpy_evidence", producer_enthalpy)
        if "gibbs_entropy_evidence" in binding and (
            not isinstance(independent, dict)
            or independent.keys() != states.keys()
            or supplied is None
        ):
            raise ValueError("neb_G_and_S_require_same_three_enthalpy_states")
        if supplied is not None or "enthalpy_evidence" in binding:
            if not isinstance(supplied, dict) or supplied.keys() != states.keys():
                raise ValueError("neb_enthalpy_requires_three_matched_states")
            values = {
                name: checked_enthalpy(
                    supplied[name],
                    temperature=h["temperature_k"],
                    reference=binding["reference_state"],
                    source=state["outcar_sha256"],
                )
                for name, state in states.items()
            }
            for species_name, value in ((a, values["initial"]), (b, values["final"])):
                previous = shared_enthalpies.setdefault(species_name, value)
                if not math.isclose(previous, value, abs_tol=1e-5, rel_tol=0):
                    raise ValueError("periodic_enthalpy_cycle_state_mismatch")
            evidence[row["ts"]]["enthalpy"] = dict(
                **directional_enthalpy(values["initial"], values["transition"], values["final"]),
                state_enthalpies_kj_mol=values,
                source_refs={name: supplied[name]["evidence_ref"] for name in states},
            )
            evidence[row["ts"]]["network_enthalpy"] = directional_enthalpy(
                values["initial" if direction == "forward" else "final"],
                values["transition"],
                values["final" if direction == "forward" else "initial"],
            )
            if producer_enthalpy is not None:
                evidence[row["ts"]]["enthalpy"]["producer_conditions"] = _producer_enthalpy(
                    r, h, states, binding["reference_state"], values
                )
            if independent is not None:
                # Keep one source value across reversals within the same
                # numerical closure used above. A larger endpoint adjustment
                # moves the reverse-bound saddle on the network energy axis.
                saddle = species[a]["g_ev"] + barriers[0]
                if direction == "reverse" and abs(source_delta - network_delta) > 1e-9:
                    saddle = species[reactant]["g_ev"] + row["forward_barrier_ev"]
                network_gibbs = dict(
                    initial=species[a]["g_ev"],
                    transition=saddle,
                    final=species[b]["g_ev"],
                )
                entropies = {
                    name: checked_gibbs_entropy(
                        independent[name],
                        values[name],
                        temperature=h["temperature_k"],
                        reference=binding["reference_state"],
                        source=states[name]["outcar_sha256"],
                        gibbs=value * EV_TO_KJ_MOL,
                    )
                    for name, value in network_gibbs.items()
                }
                start, end = ("initial", "final") if direction == "forward" else ("final", "initial")
                evidence[row["ts"]]["network_entropy"] = dict(
                    reaction_entropy_j_mol_k=entropies[end] - entropies[start],
                    forward_activation_entropy_j_mol_k=entropies["transition"] - entropies[start],
                    reverse_activation_entropy_j_mol_k=entropies["transition"] - entropies[end],
                )
                evidence[row["ts"]]["thermal_closure"] = dict(
                    basis="network_free_energy_zero",
                    state_gibbs_ev=network_gibbs,
                    state_entropy_j_mol_k=entropies,
                    forward_activation_entropy_j_mol_k=entropies["transition"]
                    - entropies["initial"],
                    reverse_activation_entropy_j_mol_k=entropies["transition"] - entropies["final"],
                    reaction_entropy_j_mol_k=entropies["final"] - entropies["initial"],
                    source_refs={
                        name: {k: pair[k]["evidence_ref"] for k in ("gibbs", "entropy")}
                        for name, pair in independent.items()
                    },
                )
    return dict(data, steps=steps), evidence


def _producer_enthalpy(report, harmonic, states, reference, base_values):
    from .bridge_thermochemistry import EV_TO_KJ_MOL, checked_enthalpy

    conditions = harmonic["fixed_cell_enthalpy_conditions"]
    pressure, pv = conditions["pressure_gpa"], conditions["pressure_volume_ev"]
    if (
        conditions["scope"] != "absolute_neb_toten_plus_vibrational_internal_energy_and_common_pv"
        or conditions["reference_state"] != reference
        or any(
            type(value) not in (int, float) or not 0 <= value < math.inf for value in (pressure, pv)
        )
        or (pressure == 0 and pv != 0)
        or harmonic["state_frequency_binding"] != "observed_frequency_poscar"
    ):
        raise ValueError("periodic_producer_enthalpy_conditions_mismatch")
    energies = report["absolute_energies_ev"]
    _require_neb_numbers(energies[0], energies[-1])
    electronic = dict(
        initial=energies[0],
        transition=energies[0] + report["forward_barrier_ev"],
        final=energies[-1],
    )
    for i, row in enumerate([harmonic, *harmonic.get("temperature_rows", [])], start=-1):
        parts = (
            states
            if i == -1
            else {key: state["temperature_rows"][i] for key, state in states.items()}
        )
        if i >= 0 and _temperature_issue(row, parts):
            # The corresponding auxiliary rate is withheld in _neb_thermal_grid.
            continue
        expected = {
            key: electronic[key] + part["vibrational_internal_energy_ev"] + pv
            for key, part in parts.items()
        }
        values = (
            base_values
            if i == -1
            else {
                key: checked_enthalpy(
                    value,
                    temperature=row["temperature_k"],
                    reference=reference,
                    source=states[key]["outcar_sha256"],
                )
                for key, value in row["enthalpy_evidence"].items()
            }
        )
        if (
            values.keys() != expected.keys()
            or any(
                not math.isclose(value / EV_TO_KJ_MOL, expected[key], rel_tol=0, abs_tol=1e-8)
                for key, value in values.items()
            )
            or (
                i >= 0
                and row["temperature_k"] == harmonic["temperature_k"]
                and any(
                    not math.isclose(value, base_values[key], rel_tol=0, abs_tol=1e-6)
                    for key, value in values.items()
                )
            )
        ):
            raise ValueError("periodic_producer_absolute_enthalpy_mismatch")
        initial, transition, final = (expected[key] for key in ("initial", "transition", "final"))
        checks = (
            (transition - initial, row["forward"]["fixed_cell_activation_enthalpy_ev"]),
            (transition - final, row["reverse"]["fixed_cell_activation_enthalpy_ev"]),
            (final - initial, row["fixed_cell_reaction_enthalpy_ev"]),
        )
        _require_neb_numbers(*(b for _, b in checks))
        if any(not math.isclose(a, b, rel_tol=0, abs_tol=1e-8) for a, b in checks):
            raise ValueError("periodic_producer_directional_enthalpy_mismatch")
    return conditions


def _neb_thermal_grid(report, harmonic, states, network_direction):
    from scipy.constants import Boltzmann

    from .kinetic_handoff import eyring_pair

    rows = harmonic["temperature_rows"]
    temperatures = [row["temperature_k"] for row in rows]
    if (
        not temperatures
        or any(not _finite_number(t) or t <= 0 for t in temperatures)
        or temperatures != sorted(set(temperatures))
        or any(
            [row["temperature_k"] for row in state["temperature_rows"]] != temperatures
            for state in states.values()
        )
    ):
        raise ValueError("inconsistent_neb_temperature_grid")

    def require_close(expected, supplied):
        _require_neb_numbers(expected, supplied)
        if not math.isclose(expected, supplied, rel_tol=0, abs_tol=1e-9):
            raise ValueError("neb_temperature_grid_thermal_closure_failed")

    rate_rows = []
    audited_rows = []
    for i, row in enumerate(rows):
        temperature = row["temperature_k"]
        components = {name: state["temperature_rows"][i] for name, state in states.items()}
        if issue := _temperature_issue(row, components):
            if temperature == harmonic["temperature_k"]:
                raise ValueError(issue)
            withheld = dict(temperature_k=temperature, status="unresolved", reason=issue)
            audited_rows.append(withheld)
            rate_rows.append(dict(withheld, forward_s_inv=None, reverse_s_inv=None))
            continue
        audited_rows.append(row)
        for name, state in components.items():
            _require_neb_numbers(
                state["temperature_k"], state["vibrational_internal_energy_ev"],
                state["vibrational_entropy_ev_per_k"],
            )
            require_close(states[name]["zero_point_energy_ev"], state["zero_point_energy_ev"])
            require_close(
                state["vibrational_internal_energy_ev"]
                - temperature * state["vibrational_entropy_ev_per_k"],
                state["frequency_correction_ev"],
            )
        barriers = []
        for direction, endpoint in (("forward", "initial"), ("reverse", "final")):
            ts, end = components["transition"], components[endpoint]
            du = ts["vibrational_internal_energy_ev"] - end["vibrational_internal_energy_ev"]
            ds = ts["vibrational_entropy_ev_per_k"] - end["vibrational_entropy_ev_per_k"]
            barrier = report[direction + "_barrier_ev"] + du - temperature * ds
            terms = row[direction]
            require_close(du, terms["delta_vibrational_internal_energy_ev"])
            require_close(ds, terms["delta_entropy_ev_per_k"])
            require_close(barrier, terms["harmonic_free_energy_barrier_ev"])
            if temperature == harmonic["temperature_k"]:
                require_close(barrier, harmonic[direction]["harmonic_free_energy_barrier_ev"])
            barriers.append(barrier)
        require_close(barriers[0] - barriers[1], row["reaction_harmonic_free_energy_ev"])
        if network_direction == "reverse":
            barriers.reverse()
        rate = dict(
            temperature_k=temperature,
            forward_barrier_ev=barriers[0],
            reverse_barrier_ev=barriers[1],
            reaction_free_energy_ev=barriers[0] - barriers[1],
            forward_s_inv=None,
            reverse_s_inv=None,
        )
        try:
            forward, reverse = eyring_pair(Boltzmann * temperature, *barriers)
        except (ValueError, ArithmeticError) as exc:
            rate.update(status="unresolved", reason=str(exc))
        else:
            rate.update(status="review", forward_s_inv=forward, reverse_s_inv=reverse)
        rate_rows.append(rate)
    return dict(
        scope="fixed_geometry_vibrational_partition_function",
        basis="eV_per_cell_for_unchanged_composition",
        rows=audited_rows,
        network_tst=dict(
            scope="unimolecular_harmonic",
            transmission_coefficient=1.0,
            network_forward_source_direction=network_direction,
            rows=rate_rows,
        ),
        frequency_sha256={name: state["outcar_sha256"] for name, state in states.items()},
    )


def _check_periodic_flags(data: object, *, observation_only: bool = False) -> None:
    if not isinstance(data, dict):
        raise ValueError("periodic_record_required")
    if issue := energy_evidence_issue(data, allow_dissociation=observation_only):
        raise ValueError(issue)


def check_energy_flags(record: dict[str, object]) -> None:
    """Apply explicit evidence failures before narrowing a free-energy record."""
    from .free_energy_checks import signed_energy_kind, support_composition

    _check_periodic_flags(record)
    if issue := species_metric_issue(record) or reaction_identity_issue(record):
        raise ValueError(issue)
    if record.get("energy_unit", "eV") != "eV":
        raise ValueError("free_energy_comparability_or_unit_mismatch")
    if "delta_static_ev" in record and signed_energy_kind(record) == "electronic":
        correction = record.get("delta_frequency_ev")
        if isinstance(correction, str):
            correction = float(correction)
        if correction is not None and (not _finite_number(correction) or correction != 0):
            raise ValueError("electronic_comparison_contains_thermal_term")
    if any("support_formula" in layer for layer in energy_source_layers(record)):
        support_composition(record)
    _check_energy_source(record)


def _check_energy_source(record: Mapping[str, object]) -> None:
    """A separately identified frame cannot silently replace a signed electronic input."""
    selected: dict[str, object] = {}
    for layer in reaction_source_layers(record)[1:]:
        if layer.get("energy_unit", "eV") != "eV" or layer.get("unit", "eV") != "eV":
            raise ValueError("free_energy_comparability_or_unit_mismatch")
        for key in ("method_profile", "method_version", "state_id", "system_ref", "energy_reference",
                    "temperature_k", "reference_state", "support_id",
                    "geometry_hash", "frame_id", "artifact_sha256", "energy_kind", "settings",
                    "atom_order", "constraints"):
            if key not in layer:
                continue
            expected = (record.get(key) if key in record or key == "frame_id"
                        else selected.setdefault(key, layer[key]))
            if not same_evidence_value(layer[key], expected):
                raise ValueError(f"periodic_energy_source_mismatch:{key}")


def _check_static_value(point: dict[str, object]) -> None:
    """Compare only copies of the selected electronic quantity, never TOTEN to sigma→0."""
    kind = point["energy_kind"]
    _check_energy_source(point)
    alias = "energy_sigma0_ev" if kind == "e_0_energy" else "total_energy_ev"
    energy = point["energy_ev"]
    for scope in energy_source_layers(point):
        if scope.get("unit", "eV") != "eV" or scope.get("energy_unit", "eV") != "eV":
            raise ValueError("free_energy_comparability_or_unit_mismatch")
        if scope.get("energy_kind", kind) != kind:
            raise ValueError("periodic_static_energy_mismatch")
        for record in (scope, scope.get("electronic"), scope.get("summary")):
            if not isinstance(record, dict):
                continue
            value = record.get(alias, energy)
            if not _finite_number(value) or value != energy:
                raise ValueError("periodic_static_energy_mismatch")
            if (record is scope or record.get("energy_kind") == kind) and (
                record.get("energy_unit", "eV") != "eV"
                or record.get("applied_corrections")
                or not _finite_number(record.get("energy_ev", energy))
                or record.get("energy_ev", energy) != energy
            ):
                raise ValueError("periodic_static_energy_mismatch")


def _electronic_point(point: dict[str, object], *, observation_only: bool = False) -> float:
    """Read the declared electronic energy without reinterpreting it as sigma→0."""
    _check_periodic_flags(point, observation_only=observation_only)
    energy = point.get("energy_ev")
    if not _finite_number(energy):
        raise ValueError("missing_static_output")
    frame = point.get("frame_id")
    if (
        point.get("electronic_converged") is not True
        or point.get("status") not in (None, "accepted", "ok")
        or point.get("applied_corrections") or point.get("energy_unit") != "eV"
        or point.get("energy_kind") not in ("e_0_energy", "total_energy")
        or not _outcar_digest(point.get("artifact_sha256"))
        or (frame is not None and (not isinstance(frame, str) or not frame.strip()))
        or any(not isinstance(value, str) or not value.strip()
               for value in (point.get("method_profile"), point.get("energy_reference")))
    ):
        raise ValueError("periodic_static_source_mismatch")
    _check_static_value(point)
    return energy


def _observation_context(source: dict[str, object]) -> dict[str, object]:
    """Preserve the limits on reuse when a raw electronic point is reviewed and resubmitted."""
    context: dict[str, object] = {}
    issue = energy_evidence_issue(source) or species_metric_issue(source) or reaction_identity_issue(source)
    for layer in reaction_source_layers(source):
        if layer.get("dissociated"):
            context["dissociated"] = True
        for field in ("state_id", "system_ref", "support_id", "reference_state", "temperature_k",
                      "formula", "support_formula", "method_version", "geometry_hash", "frame_id",
                      "settings", "atom_order", "constraints", "charge", "multiplicity", "site", "sites",
                      "endpoint_contact_state", "acceptance_withdrawn", "result_id"):
            if field in layer and not same_evidence_value(context.setdefault(field, layer[field]), layer[field]):
                issue = issue or f"periodic_energy_source_mismatch:{field}"
        if layer.get("acceptance_withdrawn") is True:
            context["acceptance_withdrawn"] = True
    if issue:
        context.update(original_species_metric_eligible=False, species_metric_issue=issue)
    return context


def _total_energy_observation(point: dict[str, object], source: dict[str, object]) -> dict[str, object]:
    energy = _electronic_point(point, observation_only=True)
    return dict(
        kind="observation", energy_kind="total_energy", energy_unit="eV",
        energy_ev=energy, artifact_sha256=point["artifact_sha256"],
        electronic_converged=True, method_profile=point["method_profile"],
        energy_reference=point["energy_reference"], scientific_qualification_passed=False,
        **_observation_context(source),
    )


def check_static_sources(row: Mapping[str, object]) -> None:
    """Recompute the signed electronic term on a common, uncorrected energy scale."""
    from .free_energy_checks import check_energy_context, formula_counts, reference_ledger

    sources = row.get("static_sources")
    coeffs = row.get("reference_stoichiometry")
    system = row.get("system_ref")
    evidence = row.get("evidence")
    static = row.get("delta_static_ev")
    if (
        not isinstance(sources, dict) or set(sources) != {"adsorbed", "support", "references"}
        or not isinstance(sources["references"], dict)
        or not isinstance(coeffs, dict) or sources["references"].keys() != coeffs.keys()
        or not coeffs or not all(map(_finite_number, coeffs.values()))
        or not isinstance(evidence, list) or not _finite_number(static)
    ):
        raise ValueError("periodic_static_sources_incomplete")
    points = [sources["adsorbed"], sources["support"], *(sources["references"][k] for k in coeffs)]
    values = [_electronic_point(p) for p in points]
    # Raw total energies remain observations. Their use as named chemical
    # components additionally requires preservation of the declared species.
    for point in points:
        if issue := species_metric_issue(point) or reaction_identity_issue(point):
            raise ValueError(issue)
        for layer in energy_source_layers(point):
            if "temperature_k" in layer and (
                not _finite_number(layer["temperature_k"]) or layer["temperature_k"] != row.get("temperature_k")
            ):
                raise ValueError("periodic_static_temperature_mismatch")
    ledger = reference_ledger(row, sources["references"], coeffs)
    if (ledger or "reference_corrections" in row) and (
        not ledger or not same_evidence_value(ledger, row.get("reference_corrections"))
        or not same_evidence_value(math.fsum(t["signed_ev"] for t in ledger.values()),
                                   row.get("delta_reference_ev"))
        or any(t["source"]["evidence_ref"] not in evidence for t in ledger.values())
    ):
        raise ValueError("reference_correction_replay_mismatch")
    adsorbate = points[0]
    for layer in reaction_source_layers(adsorbate):
        if (row.get("sites") or row.get("site")) and layer.get("endpoint_contact_state") == "no_contact":
            raise ValueError("target_surface_contact_lost")
        for field in ("sites", "site", "charge", "multiplicity"):
            if field in row and field in layer and not same_evidence_value(row[field], layer[field]):
                raise ValueError(f"target_identity_mismatch:{field}")
    for name, point in sources["references"].items():
        if any(layer.get("state_id", name) != name for layer in energy_source_layers(point)):
            raise ValueError(f"periodic_static_reference_mismatch:{name}")
        formulas = row.get("reference_formulas", {})
        if not isinstance(formulas, dict):
            raise ValueError(f"periodic_static_reference_mismatch:{name}")
        for layer in energy_source_layers(point):
            if "formula" in layer:
                issue = f"periodic_static_reference_formula_mismatch:{name}"
                if formula_counts(layer["formula"], issue) != formula_counts(formulas.get(name, name), issue):
                    raise ValueError(issue)
    if (
        not isinstance(system, str) or not system.strip()
        or any(p.get("system_ref") != system for p in points[:2])
        or points[0].get("state_id") != row["state_id"]
    ):
        raise ValueError("periodic_static_system_mismatch")
    identities: dict[str, set[str | None]] = {}
    for point in points:
        artifact = point["artifact_sha256"]
        frame = point.get("frame_id")
        used = identities.setdefault(artifact, set())
        if (
            point["energy_kind"] != points[0]["energy_kind"]
            or point["method_profile"] != row["method_profile"]
            or point["energy_reference"] != points[0]["energy_reference"]
            or artifact not in evidence
            or (frame is not None and frame not in evidence)
            or frame in used or (used and (frame is None or None in used))
        ):
            raise ValueError("periodic_static_source_mismatch")
        used.add(frame)
    check_energy_context((row,), require_gibbs=False)
    terms = [values[0], -values[1]]
    terms.extend(c * value for c, value in zip(coeffs.values(), values[2:], strict=True))
    total = math.fsum(terms)
    if not math.isclose(total, static, rel_tol=0, abs_tol=1e-9):
        raise ValueError("periodic_static_component_mismatch")


class _ElementCheck(Protocol):
    def __call__(
        self, name: str, formula: str, formulas: dict[str, str],
        coefficients: dict[str, float], *, replay: bool,
    ) -> None: ...


def _relaxation_observation(data: dict[str, object]) -> dict[str, object]:
    """Read a converged endpoint as geometry and raw energy, never as a static reference."""
    identity, structure = data.get("endpoint_identity"), data.get("endpoint_structure")
    summary, electronic = data.get("summary"), data.get("electronic")
    convergence = data.get("numerical_convergence")
    if not (isinstance(identity, dict) and isinstance(structure, dict) and isinstance(summary, dict)
            and isinstance(electronic, dict) and isinstance(convergence, dict)):
        raise ValueError("incomplete_relaxation_assessment")
    # A failed species assignment can coexist with a sound terminal SCF
    # observation. Do not waive any other blockers or numerical checks.
    blockers = data.get("blockers")
    numerical = data
    if (data.get("status") == "blocked" and isinstance(blockers, list) and blockers
            and blockers == identity.get("geometry_blockers") and identity.get("original_species_status") == "changed"
            and all(isinstance(b, str) and b.startswith(("chemical_bond_changed:", "hydrogen_owner_changed:",
                                                        "surface_contact_")) for b in blockers)
            and identity.get("retain_original_label") is False and data.get("original_species_metric_eligible") is False):
        numerical = {k: v for k, v in data.items() if k not in ("status", "blockers")}
    _check_periodic_flags(numerical, observation_only=True)
    digest = summary.get("source_sha256")
    output = electronic.get("source")
    value = summary.get("energy_sigma0_ev")
    if (
        data.get("status") not in ("accepted", "blocked") or not isinstance(blockers, list)
        or data.get("result_readable") is not True or summary.get("completed") is not True
        or not _outcar_digest(digest) or not isinstance(output, dict) or output.get("source_sha256") != digest
        or not _finite_number(value) or not _finite_number(electronic.get("energy_sigma0_ev"))
        or value != electronic["energy_sigma0_ev"] or electronic.get("last_cycle_converged") is not True
        or convergence.get("electronic") is not True or convergence.get("ionic") is not True
        or structure.get("matches_output_frame") is not True or not _outcar_digest(structure.get("sha256"))
        or structure["sha256"] != identity.get("source_poscar_sha256")
        or identity.get("retain_original_label") is not data.get("retain_original_label")
        or identity.get("original_species_status") != data.get("original_species_status")
    ):
        raise ValueError("unverified_relaxation_endpoint")
    return dict(
        kind="observation", type="relaxation_endpoint", stage="relax", source_status=data["status"],
        source_blockers=blockers, endpoint_identity=identity, endpoint_structure=structure,
        source_original_species_metric_eligible=(
            endpoint_preserved(identity, require_complete=True) and data.get("original_species_metric_eligible") is True
            and _finite_number(data.get("original_species_energy_ev")) and data["original_species_energy_ev"] == value
        ),
        numerical_convergence=convergence, active_max_force_ev_per_ang=summary.get("active_max_force_ev_per_ang"),
        force_threshold_ev_per_ang=data.get("force_threshold_ev_per_ang"),
        energy_sigma0_ev=value, outcar_sha256=digest, method_profile=data.get("method_profile"),
        method_version=data.get("method_version"), scientific_qualification_passed=False,
        original_species_metric_eligible=False, complete_free_energy_available=False,
    )


def _check_omitted_states(data: dict[str, Any]) -> None:
    """Partial describes coverage of a CHE table, never acceptance of an individual source."""
    profile = data.get("che_profile")
    missing = data.get("unavailable_states")
    impacts = data.get("reference_impacts", [])
    if (data.get("status") != "partial" or not isinstance(profile, dict)
            or profile.get("pathway_model") != "fixed_charge_che.v1"
            or not isinstance(missing, dict) or not missing or not isinstance(impacts, list)
            or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in missing.items())
            or not isinstance(data.get("rows"), list) or not data["rows"]
            or any(k in data for k in ("neb_qualification", "energy_kind", "scientific_assessment", "stage"))):
        raise ValueError("invalid_partial_free_energy_receipt")
    failed = set()
    for impact in impacts:
        if (not isinstance(impact, dict) or not _outcar_digest(impact.get("artifact_sha256"))
                or not isinstance(impact.get("states"), list) or not impact["states"]
                or not set(impact["states"]) <= missing.keys()):
            raise ValueError("invalid_reference_impact")
        failed.add((impact["artifact_sha256"], impact.get("frame_id")))
    for row in data["rows"]:
        sources = row.get("static_sources")
        if row["state_id"] in missing or not isinstance(sources, dict):
            raise ValueError("unavailable_periodic_state_in_receipt")
        for point in (sources["support"], sources["adsorbed"], *sources["references"].values()):
            if (point["artifact_sha256"], point.get("frame_id")) in failed:
                raise ValueError("unavailable_reference_frame_in_receipt")


def review_periodic(data: object) -> dict[str, object]:
    """Preserve the source qualification ceiling for existing static observations."""
    from .free_energy_checks import check_elements, check_trajectory

    validate_elements: _ElementCheck = check_elements
    validate_trajectory: Callable[[dict[str, object], str], None] = check_trajectory
    if not isinstance(data, dict):
        raise ValueError("periodic_record_required")
    if (data.get("stage") == "relax" and "endpoint_identity" in data
            and not {"scientific_assessment", "neb_qualification", "rows", "energy_kind", "delta_static_ev"} & data.keys()):
        return _relaxation_observation(data)
    # Only an independently verified raw number can outlive its original species assignment.
    source = data
    partial_table = "rows" in data and ("unavailable_states" in data or "reference_impacts" in data)
    if partial_table:
        _check_omitted_states(data)
    raw_only = ((data.get("energy_kind") in ("total_energy", "e_0_energy") or "energy_sigma0_ev" in data)
                and not {"scientific_assessment", "neb_qualification", "rows", "delta_static_ev"}.intersection(data))
    flags = {k: v for k, v in data.items() if k != "status"} if partial_table else data
    _check_periodic_flags(flags, observation_only=raw_only)
    if flags.get("status") not in (None, "accepted", "ok"):
        raise ValueError("source_not_accepted:" + str(data["status"]))
    if "neb_qualification" in data:
        report = data["neb_qualification"]
        if (
            set(data) - {"neb_qualification", "system_ref", "status", "band_diagnostics"}
            or not isinstance(report, dict)
            or not _neb_gate_open(report)
        ):
            raise ValueError("reviewable_system_bound_NEB_receipt_required")
        _check_neb_source(report)
        if (
            not _finite_number(report["harmonic_barriers"].get("temperature_k"))
            or report["harmonic_barriers"]["temperature_k"] <= 0
            or report["endpoint_comparison"]["status"] != "review"
            or report["endpoint_comparison"].get("blockers")
            or report["endpoint_comparison"].get("constant_potential_barrier", False) is not False
            or not isinstance(report["qualification_id"], str)
            or not report["qualification_id"].strip()
            or not isinstance(data.get("system_ref"), str)
            or not data["system_ref"].strip()
        ):
            raise ValueError("reviewable_system_bound_NEB_receipt_required")
        harmonic = report["harmonic_barriers"]
        if any(key in harmonic for key in ("states", "forward", "reverse")):
            _checked_neb_barriers(report)
        else:
            _neb_primary_context(report, harmonic)
            _check_neb_extensions(harmonic, report["endpoint_comparison"])
        path_checked = any(k in report for k in _NEB_PATH_FIELDS) and _check_neb_image_path(report)
        path_review = _neb_path_review(report, data)
        if all(k in report for k in ("reaction_energy_ev", "forward_barrier_ev", "reverse_barrier_ev")):
            delta = report["reaction_energy_ev"]
            forward, reverse = report["forward_barrier_ev"], report["reverse_barrier_ev"]
            _require_neb_numbers(delta, forward, reverse)
            if not math.isclose(delta, forward - reverse, rel_tol=0, abs_tol=1e-9):
                raise ValueError("network_neb_free_energy_mismatch")
        return dict(
            kind="observation",
            type="neb_qualification",
            electronic_path_checked=path_checked,
            path_review=path_review,
            qualification_id=report["qualification_id"],
            system_ref=data["system_ref"],
            method_profile=report["method_profile"],
            temperature_k=report["harmonic_barriers"]["temperature_k"],
            scientific_qualification_passed=False,
        )
    if "scientific_assessment" in data:
        if data.get("task_family") != "static" or data.get("status") != "accepted":
            raise ValueError("unverified_static_family")
        assessment = data["scientific_assessment"]
        if not isinstance(assessment, dict) or "summary" not in assessment:
            raise ValueError("unverified_static_assessment")
        if "energy_kind" in data:
            _check_static_value(data)
        data = assessment
    if data.get("energy_kind") == "total_energy":
        return _total_energy_observation(data, source)
    if "energy_kind" in data:
        if (
            data["energy_kind"] != "e_0_energy"
            or data["energy_unit"] != "eV"
            or not _outcar_digest(data["artifact_sha256"])
            or not _finite_number(data["energy_ev"])
        ):
            raise ValueError("invalid_static_point")
        _check_static_value(data)
        return dict(
            kind="observation",
            energy_sigma0_ev=data["energy_ev"],
            artifact_sha256=data["artifact_sha256"],
            scientific_qualification_passed=False,
            **_observation_context(source),
        )
    if "rows" in data:
        if (
            (not partial_table and data["status"] != "ok")
            or data["unit"] != "eV"
            or not data["rows"]
            or not data["method_profile"]
            or not _finite_number(data["temperature_k"])
            or data["temperature_k"] <= 0
        ):
            raise ValueError("invalid_free_energy_receipt")
        values = {}
        for row in data["rows"]:
            check_energy_flags(row)
            name = row["state_id"]
            components = (row["delta_static_ev"], row["delta_frequency_ev"], row["delta_reference_ev"])
            if (
                name in values
                or not name
                or not row["reference_state"]
                or not all(map(_finite_number, (row["temperature_k"], row["delta_g_ev"], *components)))
                or not isinstance(row["evidence"], list) or not row["evidence"]
                or any(not isinstance(ref, str) or not ref.strip() for ref in row["evidence"])
                or any(data[k] != row[k] for k in ("temperature_k", "unit", "method_profile"))
                or data["state_checks"][name]
                != {"identity": "graph_preserved", "element_balance": "balanced"}
                or not row["reference_stoichiometry"]
                or not math.isclose(
                    row["delta_g_ev"],
                    math.fsum(components),
                    rel_tol=0,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError("free_energy_evidence_mismatch")
            if "trajectory" in row:
                validate_trajectory(row["trajectory"], name)
            if "net_formula" in row:
                validate_elements(name, row["net_formula"], row.get("reference_formulas", {}),
                                  row["reference_stoichiometry"], replay=True)
            if "static_sources" in row:
                check_static_sources(row)
            values[name] = row
        return dict(kind="observation", states=values, scientific_qualification_passed=False,
                    **{k: data[k] for k in ("unavailable_states", "reference_impacts") if k in data})
    summary = data.get("summary", data)
    if (
        summary["completed"] is not True
        or summary.get("truncated") is True
        or summary["error_markers"]
        or not summary["source_sha256"]
        or not _finite_number(summary["energy_sigma0_ev"])
        or summary.get("source_unchanged") is False
    ):
        raise ValueError("incomplete_static_output")
    if "summary" in data and (
        data["stage"] != "static"
        or data["status"] != "accepted"
        or data["electronic"]["last_cycle_converged"] is not True
        or not _finite_number(data["electronic"]["energy_sigma0_ev"])
        or data["electronic"]["energy_sigma0_ev"] != summary["energy_sigma0_ev"]
    ):
        raise ValueError("unverified_static_assessment")
    context = _observation_context(source)
    context.setdefault("method_version", data.get("method_version"))
    return dict(
        kind="observation",
        energy_sigma0_ev=summary["energy_sigma0_ev"],
        outcar_sha256=summary["source_sha256"],
        source_status=data.get("status"),
        qualification_ceiling=data.get("qualification_ceiling"),
        input_sha256=data.get("input_sha256"),
        method_profile=data.get("method_profile"),
        scientific_qualification_passed="summary" in data
        and data.get("scientific_qualification_passed") is True and "species_metric_issue" not in context,
        **context,
    )
