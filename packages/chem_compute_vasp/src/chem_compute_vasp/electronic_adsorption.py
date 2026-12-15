"""Electronic adsorption energies from three local VASP runs per observation."""

import math
from collections import Counter

from chem_compute_vasp.electronic_compatibility import method_evidence


def energy_fields(run):
    def finite(value):
        return float(value) if value is not None and math.isfinite(value) else None

    return dict(
        total_ev=finite(run.final_energy),
        electrons=finite(run.parameters.get("NELECT")),
        corrections={
            k: run.parameters.get(k, run.incar.get(k))
            for k in ("LDIPOL", "IDIPOL", "LSOL", "EB_K", "EFIELD", "NELECT_EXTRA")
        },
    )


def reference(root, spec, cache):
    from chem_compute_vasp.electronic_bands import read_band_run
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file

    key = (spec["path"], spec["source_sha256"].lower())
    if key not in cache:
        verified = verified_file(root, spec, 512_000_000)
        if verified[0].suffix.lower() != ".xml":
            raise ValueError("reference_xml_required")
        run = read_band_run(verified[0])
        unchanged([verified])
        cache[key] = (
            verified,
            dict(
                **energy_fields(run),
                **method_evidence(run),
                symbols=run.atomic_symbols,
                lattice_angstrom=run.final_structure.lattice.matrix.tolist(),
                electronic_converged=bool(run.converged_electronic),
                ionic_converged=bool(run.converged_ionic),
            ),
        )
    stamp, record = cache[key]
    unchanged([stamp])
    return record


def difference(ads, clean, gas, meta):
    import numpy as np

    if Counter(ads["symbols"]) != Counter(clean["symbols"]) + Counter(meta["species"]):
        raise ValueError("clean_composition_mismatch")
    if Counter(gas["symbols"]) != Counter(meta["species"]):
        raise ValueError("isolated_composition_mismatch")
    if not np.allclose(clean["lattice_angstrom"], ads["lattice_angstrom"], atol=1e-5, rtol=0):
        raise ValueError("clean_lattice_mismatch")
    for role, run in (("adsorbed", ads), ("clean", clean), ("isolated", gas)):
        if not run["electronic_converged"] or not run["ionic_converged"]:
            raise ValueError(role + "_convergence_unconfirmed")
        if run["total_ev"] is None or run["electrons"] is None:
            raise ValueError(role + "_energy_or_electrons_missing")
        if run["method_issues"]:
            raise ValueError(role + "_method:" + ",".join(run["method_issues"]))
        if run["method"]["ICHARG"] >= 10:
            raise ValueError(role + "_non_self_consistent")
        if any(
            ads["potential_titles"].get(el) != title
            for el, title in run["potential_titles"].items()
        ):
            raise ValueError(role + "_potential_mismatch")
        for field, value in run["method"].items():
            if field in {"NEDOS", "LORBIT"} or (
                role == "isolated" and field in {"kpoints", "ISPIN"}
            ):
                continue
            if ads["method"][field] != value:
                raise ValueError(role + "_method_mismatch:" + field)
        if ads["corrections"] != run["corrections"]:
            raise ValueError(role + "_correction_mismatch")
    if not math.isclose(
        ads["electrons"], clean["electrons"] + gas["electrons"], abs_tol=1e-6, rel_tol=0
    ):
        raise ValueError("electron_imbalance")
    return math.fsum([ads["total_ev"], -clean["total_ev"], -gas["total_ev"]])


def study(root, config, base, metadata, audit, rows, units):
    sources = {s["id"]: s for s in base["sources"]}
    observations = []
    cache = {}
    blockers = []
    for key in base["feature_matrix"]["samples"]:
        spec = config["files"].get(key, {}).get("energy")
        meta = metadata[key]
        obs = dict(
            sample_id=key,
            source_sha256=audit[key]["source_sha256"],
            **meta,
            delta_e_ev=None,
            reason=None,
        )
        observations.append(obs)
        try:
            if not spec or "species" not in meta:
                raise ValueError("missing_energy_or_adsorption_metadata")
            obs.update(spec)
            if key not in sources:
                raise ValueError("missing_adsorbed_xml")
            if "adsorption" in audit[key]["issues"]:
                raise ValueError(audit[key]["issues"]["adsorption"])
            if (
                base.get("source_checks", {}).get(key, {}).get("structure", {}).get("status")
                != "matched"
            ):
                raise ValueError("adsorbed_structure_unchecked")
            ads = sources[key]
            clean = reference(root, spec["clean"], cache)
            gas = reference(root, spec["isolated"], cache)
            obs["terms_ev"] = [r["total_ev"] for r in (ads, clean, gas)]
            obs["delta_e_ev"] = difference(ads, clean, gas, meta)
        except Exception as exc:
            obs["reason"] = str(exc)[:200]
            blockers.append(key + ":" + obs["reason"])
    return dict(
        summary=dict(blockers=blockers),
        observations=observations,
        convention="Vasprun.final_energy: adsorbed - clean - one isolated adsorbate (eV/cell)",
        scientifically_qualified=False,
    )
