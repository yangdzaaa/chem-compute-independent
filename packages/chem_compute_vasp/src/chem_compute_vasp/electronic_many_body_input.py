"""Read-only evidence review of GW/BSE INCAR inputs."""

import re
from pathlib import Path

from chem_compute_vasp.electronic_spectra import GW_ALGORITHMS


def many_body_input(path, item):
    from pymatgen.io.vasp.inputs import Incar

    controls = item["input_context"]
    version = controls["vasp_version"]
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+[a-z]?)?", version)
    if not match:
        raise ValueError("vasp_version_number_required")
    major, minor = map(int, match.groups())
    incar = Incar.from_file(path)
    algorithm = str(incar.get("ALGO", "")).casefold()
    artifacts = controls.get("artifacts", {})
    system = controls.get("system", "unknown")
    issues = {}
    required = []
    if algorithm in GW_ALGORITHMS:
        family = "gw"
        route = "single_step_available" if (major, minor) >= (6, 3) and "NBANDS" not in incar else "two_step_review"
        iteration_tag = "NELMGW" if (major, minor) >= (6, 3) else "NELM"
        if iteration_tag not in incar:
            issues["iteration_control"] = "explicit_version_specific_iteration_tag_missing"
        if route == "two_step_review":
            required.append("wavecar")
            if system == "insulator" and incar.get("LOPTICS"):
                required.append("waveder")
        if system == "metal" and incar.get("LOPTICS"):
            issues["optics"] = "review_optical_derivatives_for_metal"
    elif algorithm == "bse":
        family = "bse"
        route = "model_screening" if incar.get("LMODELHF") else "screened_kernel"
        iteration_tag = None
        required.extend(("wavecar", "waveder"))
        if route == "screened_kernel":
            required.append("screened_kernel")
            if "screened_kernel" in artifacts:
                kernel_name = Path(artifacts["screened_kernel"]["path"]).name
                if system in {"slab", "molecule"} and not re.fullmatch(r"WFULL\d+\.tmp", kernel_name):
                    issues["screened_kernel"] = "full_screened_kernel_required_for_nonbulk"
                else:
                    issues["kernel_coverage"] = "screened_kernel_qpoint_coverage_unverified"
        for key in ("NBANDSO", "NBANDSV", "OMEGAMAX"):
            if key not in incar:
                issues[key] = "explicit_bse_transition_window_missing"
    else:
        raise ValueError("gw_or_bse_incar_algorithm_required")
    if system == "unknown":
        issues["system"] = "ground_state_regime_not_declared"
    for role in required:
        if role not in artifacts:
            issues[role] = "required_input_evidence_missing"
    tags = (
        "ALGO", "ISMEAR", "SIGMA", "NBANDS", "NBANDSO", "NBANDSV", "OMEGAMAX",
        "LOPTICS", "LPEAD", "LMODELHF", "AEXX", "HFSCREEN", "ENCUTGW", "NOMEGA", "NELM", "NELMGW",
    )
    return {
        "response_status": "partial" if issues else "observed",
        "method_evidence": {"family": family, "route": route, "declared_vasp_version": version},
        "declared_system": system,
        "iteration_control_tag": iteration_tag,
        "incar_controls": {key: incar[key] for key in tags if key in incar},
        "required_artifact_roles": required,
        "digest_verified_artifacts": artifacts,
        "artifact_compatibility": "unverified",
        "issues": issues,
        "recovery": "recover inputs and verify common basis, k-grid, spin and run ancestry" if issues else None,
    }
