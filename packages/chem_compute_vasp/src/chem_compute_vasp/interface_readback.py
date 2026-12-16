"""Read the final VASP interface settings and the last reported Fermi level."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from chem_compute_core.log_stream import scan_text_log

from chem_compute_vasp.input_validation import last_finite_record_float
from chem_compute_vasp.text_output import ElectronicCycleTracker


def interface_readback(path: Path, family: str, tags: dict[str, str],
                       effective_settings: dict[str, str], *, expected_sha256: str,
                       potential_tolerance_ev: float | None) -> dict[str, Any]:
    required = {
        "implicit_solvent": {"LSOL"},
        "constant_potential": {"LSOL", "EFERMI_REF"},
        "electric_field": {"LDIPOL", "IDIPOL", "EFIELD"},
        "explicit_water": set(),
    }[family]
    required |= tags.keys() & {"EB_K", "ISOL", "LAMBDA_D_K", "TAU", "DIPOL", "LDIPOL", "IDIPOL", "EFIELD"}
    blockers = ["interface_setting_not_echoed:" + key for key in sorted(required - effective_settings.keys())]
    if family in {"implicit_solvent", "constant_potential"} and tags.get("LSOL", "").upper().strip(".") not in {
        "T", "TRUE",
    }:
        blockers.append("interface_requires_lsol")
    if family == "electric_field":
        if tags.get("LDIPOL", "").upper().strip(".") not in {"T", "TRUE"}:
            blockers.append("interface_field_requires_dipole_correction")
    elif family != "constant_potential" and "EFERMI_REF" in effective_settings:
        blockers.append("constant_potential_echo_in_other_interface_family")
    last_fermi = None
    solvation_banner = False
    cycles = 0

    def consume(text: str) -> None:
        nonlocal last_fermi, solvation_banner, cycles
        for line in text.splitlines():
            if re.match(r"^\s*vasp\.\d", line, re.I):
                last_fermi, solvation_banner, cycles = None, False, 0
            if (iteration := ElectronicCycleTracker.ITERATION.search(line)) and int(iteration[2]) == 1:
                last_fermi = None
                cycles += 1
            if re.search(r"\bE-fermi\s*:", line, re.I):
                last_fermi = last_finite_record_float(line, r"\bE-fermi\s*:")
            if re.search(r"\bVASPsol\+\+", line, re.I):
                solvation_banner = True

    source = scan_text_log(path, consume)
    if (not source["source_unchanged"] or source["truncated"]
            or source["source_sha256"] != expected_sha256):
        blockers.append("interface_outcar_changed_or_truncated")
    result = {
        "blockers": blockers, "outcar_sha256": source["source_sha256"],
        "effective_settings": {key: effective_settings[key] for key in sorted(required & effective_settings.keys())},
        "final_reported_fermi_ev": last_fermi,
        "source_kind": "vasp_outcar", "vaspsolpp_banner_observed": solvation_banner,
        "constant_potential_verified": False,
    }
    if family == "constant_potential":
        if not solvation_banner:
            blockers.append("vaspsolpp_output_marker_missing")
        if potential_tolerance_ev is None or not math.isfinite(potential_tolerance_ev) or potential_tolerance_ev <= 0:
            blockers.append("positive_fermi_readback_tolerance_required")
        if cycles == 0 or last_fermi is None:
            blockers.append("final_cycle_fermi_missing")
        elif "EFERMI_REF" in effective_settings and potential_tolerance_ev is not None:
            target = float(effective_settings["EFERMI_REF"])
            if not math.isfinite(target) or target >= 0:
                blockers.append("invalid_executed_fermi_reference")
            else:
                residual = last_fermi - target
                result.update(raw_fermi_reference_ev=target, raw_fermi_residual_ev=residual,
                              tolerance_ev=potential_tolerance_ev)
                if abs(residual) > potential_tolerance_ev:
                    blockers.append("reported_fermi_outside_reference_tolerance")
        result["evidence_ceiling"] = "raw_fermi_readback"
    return {**result, "status": "partial" if blockers else "observed"}
