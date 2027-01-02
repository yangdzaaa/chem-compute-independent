"""Read-only, source-bound clean reference preview; never a restart or a submission."""

import math
import re
from pathlib import Path

from chem_compute_vasp.calculation_analysis import outcar_method_setting_matches
from chem_compute_vasp.incar_annotations import normalize_incar_tags

from servers.vasp_adsorption_inventory import review_archive

_ALLOWED = {
    "task_family", "clean_static_source", "workdir", "write", "defer_potcar", "prefer_vaspkit",
    "periodic_boundary_flags", "incar_overrides", "parameter_reasons", "expected_collinear_moments_mu_b",
    "vasp_version", "require_task_reasons", "execution_mode", "decision_context", "execution_binding",
}


def _settings(record, tag):
    xml, log = record[5:]
    sources = [("xml.incar", xml.values["incar"], xml.prior["incar"]),
               ("outcar.incar", log.echo, log.prior_echo)]
    if tag != "MAGMOM":  # program defaults/projected final moments are not declared seeds
        sources[:0] = [("xml.parameters", xml.values["parameters"], xml.prior["parameters"]),
                       ("outcar.parameters", log.parameters, log.prior_parameters)]
    return [(source, value) for source, tags, prior in sources if tag in tags
            for value in (tags[tag], *prior.get(tag, []))]


def _archived_charge(record):
    """Balance the pseudopotential valences against effective NELECT, never atom oxidation states."""
    data = record[0].parsed_result.data
    layout = data["contcar_summary"]
    blocks = data["vasprun_summary"].get("adsorption_species_blocks", {})
    valence = {}
    neutral = None
    if (blocks.get("valence_electrons") and blocks["species"] == layout["species"]
            and blocks["counts"] == layout["counts"] and len(set(blocks["species"])) == len(blocks["species"])):
        valence = dict(zip(blocks["species"], blocks["valence_electrons"], strict=True))
        total = sum(n * v for n, v in zip(blocks["counts"], blocks["valence_electrons"], strict=True))
        if math.isfinite(total):
            neutral = total
    values = _settings(record, "NELECT")
    observed = [v for source, v in values if source.endswith(".parameters")]
    electrons = None
    if observed and all(outcar_method_setting_matches("NELECT", observed[0], v) for _, v in values):
        try:
            n = float(observed[0].upper().replace("D", "E"))
            if math.isfinite(n) and n > 0:
                electrons = n
        except ValueError:
            pass
    return dict(paw_valence_electrons=valence, neutral_electrons=neutral, nelect=electrons,
                nelect_sources=values, charge_e=None if electrons is None or neutral is None else neutral - electrons)


def _charge_review(bound):
    runs = {role: _archived_charge(bound[role]) for role in ("clean", "isolated", "covered")}
    covered = runs["covered"]["paw_valence_electrons"]
    conflicts = {}
    for role in ("clean", "isolated"):
        for symbol, value in runs[role]["paw_valence_electrons"].items():
            if symbol in covered and not math.isclose(value, covered[symbol], rel_tol=0, abs_tol=1e-6):
                conflicts[symbol] = {role: value, "covered": covered[symbol]}
    # The archive screen already verified the one-cell composition hypothesis.
    delta = None
    if all(r["charge_e"] is not None for r in runs.values()):
        delta = runs["covered"]["charge_e"] - runs["clean"]["charge_e"] - runs["isolated"]["charge_e"]
    return dict(runs=runs, valence_conflicts=conflicts, residual_e_if_fixed_charge=delta,
                scope="Archive only, not the new input. Assuming fixed charges and one isolated cell: "
                      "q/e = sum(count * XML atomtypes.valence) - NELECT; residual = covered - clean - isolated. "
                      "Unknown if incomplete. Not oxidation states, potential control or proof of identical PAWs. "
                      "A nonzero residual may require a declared electron reservoir.")


def preview(args, compile_bundle):
    if (args["task_family"] != "static" or args.get("write") is not False or args.get("prefer_vaspkit")
            or not args.get("defer_potcar") or set(args) - _ALLOWED):
        raise ValueError("clean_static_requires_only_reviewed_source_and_deferred_preview")
    source = args["clean_static_source"]
    bound = dict(group_sha256=source["group_sha256"])
    review_archive(dict(clean_search_root=source["clean_search_root"], task_id="recheck"), preview_source=bound)
    if "pins" not in bound:
        raise ValueError("clean_static_source_or_gap_changed")
    clean, covered = bound["clean"], bound["covered"]
    bare = bound["pins"]["clean_slab"]
    target = covered[0].parsed_result.data["outcar_summary"]["adsorption_energy_settings"]
    grid = target["xml_grid"]
    selected = normalize_incar_tags(args.get("incar_overrides", {}))
    if {"KSPACING", "KGAMMA"} & selected.keys():
        raise ValueError("clean_static_requires_matched_kpoints")
    tags = {"ENCUT": target["cutoff_ev"], "NSW": 0, "ISTART": 0, "ICHARG": 2}
    origins = {"ENCUT": "covered:executed", "NSW": "static", "ISTART": "fresh_scf", "ICHARG": "fresh_scf"}
    for key in tags.keys() & selected.keys():
        if not outcar_method_setting_matches(key, str(selected[key]), str(tags[key])):
            raise ValueError(f"clean_static_setting_conflict:{key}")
    charge = _charge_review(bound)
    delta = charge["residual_e_if_fixed_charge"]
    missing, observed = [], {}
    for tag in ("GGA", "ISMEAR", "SIGMA", "ISPIN", "NELECT", "MAGMOM"):
        roles = ("clean",) if tag in ("NELECT", "MAGMOM") else ("covered", "clean") if tag == "ISPIN" else ("covered",)
        values = [(f"{role}:{origin}", value) for role in roles for origin, value in _settings(bound[role], tag)]
        observed[tag] = values
        if tag == "MAGMOM" and str(tags.get("ISPIN")) != "2":
            continue
        if tag == "NELECT" and source.get("neutral"):
            if tag in selected:
                raise ValueError("clean_static_neutral_nelect_conflict")
            origins[tag] = "explicit_neutral_defer_to_PAW"
            continue
        if (tag == "NELECT" and tag not in selected and
                (charge["valence_conflicts"] or (delta is not None and abs(delta) > 1e-6))):
            missing.append(tag)
            continue
        if tag in selected:
            if tag == "GGA" and any(not outcar_method_setting_matches(tag, str(selected[tag]), v) for _, v in values):
                raise ValueError("clean_static_setting_conflict:GGA")
            tags[tag] = selected[tag]
        elif (values and re.fullmatch(r"[a-zA-Z0-9.+* \t-]+", values[0][1])
              and all(outcar_method_setting_matches(tag, values[0][1], val) for _, val in values[1:])):
            origins[tag], tags[tag] = values[0]
        else:
            missing.append(tag)
    tags.update(selected)
    origins.update(dict.fromkeys(selected, "explicit_override"))
    if "ISPIN" in tags and str(tags["ISPIN"]) not in ("1", "2"):
        raise ValueError("clean_static_ispin_invalid")
    if "MAGMOM" in tags and str(tags.get("ISPIN")) == "1":
        raise ValueError("clean_static_magmom_requires_spin")
    if "NELECT" in tags:
        n = float(str(tags["NELECT"]).upper().replace("D", "E"))
        if not math.isfinite(n) or n <= 0:
            raise ValueError("clean_static_nelect_invalid")
    # This handoff is for plain collinear calculations. Never reduce an
    # observed spinor, hybrid or Hubbard calculation to a semilocal template.
    for tag in ("LSORBIT", "LNONCOLLINEAR", "LHFCALC", "LDAU", "METAGGA", "LDIPOL", "IVDW"):
        values = [v for record in (covered, clean) for _, v in _settings(record, tag)]
        if any(v.strip(".").upper() not in {"", "F", "FALSE", "0", "--", "NONE"} for v in values):
            missing.append(f"special_method_review:{tag}")
    versions = {}
    for role in ("clean", "covered"):
        data = bound[role][0].parsed_result.data
        header = data["outcar_summary"].get("version_line")
        m = re.match(r"\s*vasp\.(\d+\.\d+\.\d+)", header or "", re.I)
        if m:
            versions[role + ":OUTCAR"] = m[1]
        if xml_version := data["vasprun_summary"].get("generator_version"):
            versions[role + ":xml"] = xml_version
    choices = set(versions.values())
    version = args.get("vasp_version", next(iter(choices)) if len(choices) == 1 else "").strip()
    if not version:
        missing.append("vasp_version")
    if sum(args.get("periodic_boundary_flags", [])) != 2:
        missing.append("periodic_boundary_flags")
    differences = {}
    for key in ("ISPIN", "ISMEAR", "SIGMA"):
        values = {role: _settings(bound[role], key) for role in ("clean", "covered")}
        if key in tags:
            values["preview"] = [(origins[key], str(tags[key]))]
        entries = [v for sources in values.values() for _, v in sources]
        if entries and any(not outcar_method_setting_matches(key, entries[0], v) for v in entries[1:]):
            differences[key] = values
    detail = dict(
        archive_charge_review=charge, slab_setting_differences=differences,
        source=bound["pins"], grid=grid, incar=tags, origins=origins, unresolved=missing,
        observed_settings=observed, observed_versions=versions, target_version=version, version_override="vasp_version" in args,
        scope="Draft only. Confirm the same PAW valence and method. Recheck spin, charge, smearing and corrections. "
              "Only bare-slab electron count and explicit input seeds are carried. Other template tags "
              "are not recovered protocol. No POTCAR, CHGCAR or WAVECAR transfer.",
    )
    if missing:
        return dict(status="partial", clean_static_review=detail, files_written=False, can_promote_to_success=False)
    scheme = "Gamma" if grid["centering"].lower() == "gamma" else "Monkhorst-Pack"
    prepared = dict(args)
    prepared.pop("clean_static_source")
    prepared.update(poscar_path=str(Path(bare["output_directory"]) / "CONTCAR"),
                    expected_structure_sha256=bare["expected_contcar_sha256"], prefer_vaspkit=False,
                    kpoints_strategy=scheme.lower(), kpoints=grid["divisions"], shift=grid["usershift"],
                    expected_kpoints=dict(mesh=grid["divisions"], shift=grid["usershift"], centering=scheme),
                    incar_overrides=tags, vasp_version=version)
    return dict(compile_bundle(prepared), clean_static_review=detail, files_written=False,
                can_promote_to_success=False)
