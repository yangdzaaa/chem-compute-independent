"""Bind selected trajectory frames to the existing daily VASP renderer."""

import hashlib
import json
import math
from io import StringIO
from pathlib import PurePath

import numpy as np
from ase.io import read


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
            or result["xdatcar_steps"] != tags["NSW"]
            or not math.isfinite(result["temperature_last"])
            or result["temperature_last"] <= 0
        ):
            raise ValueError("incomplete_aimd_trajectory")
        obs = dict(
            temperature_last_k=result["temperature_last"],
            steps=tags["NSW"],
            workdir=result["workdir"],
        )
    else:
        profile = request["method_profile"]
        if (
            result["status"] != "accepted"
            or result["stage"] != "static"
            or result["blockers"]
            or result["method_profile"] != profile["profile_id"]
            or result["method_version"] != profile["version"]
            or result["summary"]["completed"] is not True
            or result["summary"]["error_markers"]
            or result["electronic"]["last_cycle_converged"] is not True
            or not math.isfinite(result["electronic"]["energy_sigma0_ev"])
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
    selection = dict(binding["selection"])
    settings = selection.pop("vasp")
    if selection.get("target") != "dft" or "md_analysis" in selection:
        raise ValueError("static_selection_from_same_md_required")
    md = request["md_analysis"]
    selected = select_snapshot(dict(selection, md_analysis=md))
    plan = periodic_plan(selected, settings, binding["assessment"], render)
    obs = plan["observation"]
    name = binding["species"]
    species = dict(request["species"][name])
    state = dict(binding["state"])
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
        or state["imaginary_modes"] != 0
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
        adsorbate_ids=ids,
        selected_frame=selected["md_source"]["selected_frame"],
        input_sha256=plan["input_sha256"],
    )
