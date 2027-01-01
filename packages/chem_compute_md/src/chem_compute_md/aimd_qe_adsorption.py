"""One adsorbed cell minus its bare support and one complete adsorbate reference."""

import hashlib
import json
import math
from io import StringIO
from pathlib import Path
from typing import Literal

import numpy as np
from ase.formula import Formula
from ase.io.espresso import read_fortran_namelist, units
from pydantic import Field, StrictInt

from .aimd_local_input import Parameters
from .aimd_local_run import Continuation, _read
from .aimd_qe_mesh import NATIVE_XML, _configuration


class QeElectronic(Parameters):
    adsorbed: Continuation
    support: Continuation
    adsorbate: Continuation
    reference_model: Literal["molecule_in_box", "frozen_layer"]
    adsorbate_indices_1based: list[StrictInt] = Field(
        min_length=1, description="Adsorbed-cell rows in adsorbate reference order. Remaining rows follow bare support order."
    )


def _point(record, pin, role):
    if record.get("receipt_sha256") != pin.receipt_sha256:
        raise ValueError(f"{role}:qe_receipt_missing_or_changed")
    if (record.get("state"), record.get("engine"), record.get("task")) != ("finished", "qe", "single_point"):
        raise ValueError(f"{role}:qe_single_point_not_intact")
    point = record["parsed_trajectory"].get("qe_single_point") or {}
    if (point.get("scf") != "converged" or point.get("energy_basis") != "fixed_occupation_total_per_cell"
            or point.get("verification") not in ("stdout_only", "xml_and_stdout")
            or not math.isfinite(point["total_energy_ev"])):
        raise ValueError(f"{role}:qe_static_energy_unconfirmed")
    raw = _read(Path(record["attempt_path"]) / "aimd.in", 1024**2)
    config = _configuration(record, raw)
    sections, _ = read_fortran_namelist(StringIO(raw.decode()))
    # Cell, species and grid are compared by role. No other namelist difference
    # is allowed, including changes to cutoffs, occupations, charge or XC.
    settings = {name: dict(values) for name, values in sections.items()}
    for field in ("nat", "ntyp"):
        settings["system"].pop(field)
    grid = point["declared_sampling"]
    return dict(
        **config, settings=settings, receipt_sha256=pin.receipt_sha256,
        formula=str(Formula.from_dict(config["composition"])),
        periodic_boundary_flags=point["periodic_boundary_flags"],
        mesh=grid["mesh"], offsets=grid["offsets"], verification=point["verification"],
        stdout_ev=point["total_energy_ev"], xml_hartree=point.get("xml_total_energy_hartree"),
    )


def _match(configs, model):
    whole, slab, guest = configs
    for other in (slab, guest):
        for field in ("version", "executable_sha256", "settings"):
            if whole[field] != other[field]:
                raise ValueError(f"qe_adsorption_changed_{field}")
        if not other["potential_sha256"].items() <= whole["potential_sha256"].items():
            raise ValueError("qe_adsorption_inconsistent_pseudopotentials")
    if sum(whole["periodic_boundary_flags"]) != 2:
        raise ValueError("qe_adsorption_requires_explicit_surface_axes")
    for other in ([slab, guest] if model == "frozen_layer" else [slab]):
        for field in ("cell_angstrom", "periodic_boundary_flags", "mesh", "offsets"):
            if whole[field] != other[field]:
                raise ValueError(f"qe_adsorption_changed_{field}")
    if model == "molecule_in_box" and (
        any(guest["periodic_boundary_flags"]) or guest["mesh"] != [1, 1, 1] or any(guest["offsets"])
    ):
        raise ValueError("qe_molecule_requires_explicit_nonperiodic_axes_and_gamma")


def electronic_row(request, read_status):
    """Produce an electronic static_sources row, without fabricating thermal terms."""
    records, configs = [], []
    for role in ("adsorbed", "support", "adsorbate"):
        pin = getattr(request, role)
        record = read_status(pin)
        configs.append(_point(record, pin, role))
        records.append(record)
    model = request.reference_model
    _match(configs, model)
    whole, slab, guest = configs
    indices = [i - 1 for i in request.adsorbate_indices_1based]
    order = range(len(whole["symbols"]))
    if len(set(indices)) != len(indices) or not all(i in order for i in indices):
        raise ValueError("qe_adsorbate_indices_invalid")
    rest = [i for i in order if i not in indices]
    for selected, fragment in ((rest, slab), (indices, guest)):
        if [whole["symbols"][i] for i in selected] != fragment["symbols"]:
            raise ValueError("qe_fragment_composition_or_order_mismatch")
    xyz = np.asarray(whole["positions_angstrom"])
    unchanged = np.allclose(xyz[rest], slab["positions_angstrom"], rtol=0, atol=1e-8)
    displacement = xyz[indices] - np.asarray(guest["positions_angstrom"])
    translated = np.allclose(displacement, displacement[0], rtol=0, atol=1e-8)
    if model == "frozen_layer" and not (unchanged and translated):
        raise ValueError("qe_frozen_interaction_requires_unchanged_fragments")

    use_xml = all(c["verification"] == "xml_and_stdout" for c in configs)
    source = NATIVE_XML if use_xml else "stdout.log"
    profile = "qe:" + hashlib.sha256(json.dumps(
        [whole[key] for key in ("version", "executable_sha256", "potential_sha256", "settings")],
        sort_keys=True,
    ).encode()).hexdigest()
    reference = "qe_fixed_occupation_total:" + model
    state = whole["run_id"]
    system = slab["input_deck_sha256"]
    for config, record in zip(configs, records, strict=True):
        config.update(
            energy_ev=config["xml_hartree"] * units["Hartree"] if use_xml else config["stdout_ev"],
            energy_unit="eV", energy_kind="total_energy", electronic_converged=True,
            method_profile=profile, method_version=config["version"], energy_reference=reference,
            artifact_sha256=record["output_artifacts"][source]["sha256"], artifact_name=source,
        )
    whole.update(state_id=state, system_ref=system)
    slab.update(system_ref=system)
    key = guest["formula"]
    guest.update(state_id=key)
    # A different cell, mesh or molecule box means a different subtraction
    # even when the chemical formula and all method labels are identical.
    pair = hashlib.sha256(json.dumps([
        profile, model, *[(c["receipt_sha256"], c["input_deck_sha256"], c["artifact_sha256"])
                          for c in (slab, guest)],
    ]).encode()).hexdigest()
    return dict(
        reference_pair_sha256=pair,
        state_id=state, system_ref=system, method_profile=profile, method_version=whole["version"],
        energy_reference=reference, unit="eV", energy_kind="electronic",
        static_sources=dict(adsorbed=whole, support=slab, references={key: guest}),
        reference_stoichiometry={key: -1}, net_formula=key, reference_formulas={key: key},
        evidence=[c["artifact_sha256"] for c in configs],
        delta_static_ev=math.fsum([whole["energy_ev"], -slab["energy_ev"], -guest["energy_ev"]]),
        adsorbate_indices_1based=request.adsorbate_indices_1based, reference_model=model,
        support_positions_unchanged=bool(unchanged), guest_matches_up_to_translation=bool(translated),
        quantity="frozen_layer_interaction" if model == "frozen_layer" else "fixed_geometry_adsorption",
        scope="E(covered) - E(clean) - E(reference) per supplied cell; negative means lower electronic energy. "
              "Three-dimensional periodic images remain. No thermal, entropy, relaxation or convergence claim.",
    )
