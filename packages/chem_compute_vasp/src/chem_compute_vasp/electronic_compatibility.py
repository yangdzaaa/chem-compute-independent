"""Compare the recorded VASP settings, independently of downstream label qualification."""

import json
import math
from collections import defaultdict
from typing import Any


def dipole_controls(run: Any) -> dict[str, Any]:
    """Retain the field and its frame even when VASP lists them only in INCAR."""
    incar = getattr(run, "incar", {})
    return {
        key: run.parameters.get(key, incar.get(key))
        for key in ("EFIELD", "LDIPOL", "IDIPOL", "DIPOL")
    }


def dos_spin_control(run: Any) -> dict[str, Any]:
    """Collinear electron-count constraint, not a local moment or spin-axis measurement."""
    if run.parameters.get("ISPIN") != 2:
        return {}
    targets = {}
    for name, fields in (("parameters", run.parameters), ("incar", getattr(run, "incar", {}))):
        if "NUPDOWN" not in fields:
            continue
        try:
            value = float(fields["NUPDOWN"])
        except (TypeError, ValueError, OverflowError):
            return {"status": "invalid"}
        if not math.isfinite(value):
            return {"status": "invalid"}
        targets[name] = value
    if not targets:
        return {}
    if len(set(targets.values())) > 1:
        return {"status": "conflict", "sources": targets}
    target = next(iter(targets.values()))
    return {"status": "unconstrained" if target == -1 else "fixed", "value": target, "sources": targets}


def method_evidence(run):
    params = run.parameters
    incar = getattr(run, "incar", {})
    fields = [
        "ISPIN",
        "LSORBIT",
        "LNONCOLLINEAR",
        "LORBIT",
        "GGA",
        "LMETAGGA",
        "LHFCALC",
        "LDAU",
        "LUSE_VDW",
        "PREC",
        "LASPH",
        "NEDOS",
        "ICHARG",
        "EDIFF",
        "ISMEAR",
        "SIGMA",
    ]
    if params.get("LMETAGGA"):
        fields.append("METAGGA")
    if params.get("LDAU"):
        fields.extend(["LDAUTYPE", "LDAUU", "LDAUJ", "LDAUL"])
    if params.get("LHFCALC"):
        fields.extend(["AEXX", "HFSCREEN"])
    if params.get("LORBIT") in (0, 1, 2, 5):
        fields.append("RWIGS")
    if params.get("LORBIT") == 14:
        fields.extend(["EMIN", "EMAX"])
    method = {k: params.get(k) for k in fields}
    origins = {k: "parameters" for k in fields if method[k] is not None}
    issues = []
    for field in fields:
        if (
            field in incar
            and field in params
            and field not in ("GGA", "PREC")
            and incar[field] != params[field]
        ):
            issues.append(f"parameter_conflict:{field}")
    if (
        params.get("GGA")
        and incar.get("GGA")
        and str(incar["GGA"]).upper() != str(params["GGA"]).upper()
    ):
        issues.append("parameter_conflict:GGA")
    if params.get("LMETAGGA") is False and str(incar.get("METAGGA", "")).upper() not in (
        "",
        "NONE",
    ):
        issues.append("parameter_conflict:METAGGA")
    for key, aliases in {"ENCUT": ("ENCUT", "ENMAX"), "IVDW": ("IVDW",)}.items():
        values = [(f"parameters.{k}", params[k]) for k in aliases if params.get(k) is not None]
        if incar.get(key) is not None:
            values.append((f"incar.{key}", incar[key]))
        method[key] = values[0][1] if values else None
        if values:
            origins[key] = values[0][0]
            if any(v != method[key] for _, v in values):
                issues.append(f"parameter_conflict:{key}")
    kp = getattr(run, "kpoints", None)
    method["kpoints"] = None
    if kp and str(kp.style) in ("Gamma", "Monkhorst") and len(kp.kpts) == 1:
        method["kpoints"] = [str(kp.style), list(kp.kpts[0]), list(kp.kpts_shift)]
    method["vasp_version"] = getattr(run, "vasp_version", None)
    if method["vasp_version"] and not str(method["vasp_version"]).startswith(("5.", "6.")):
        issues.append("unrecognized_vasp_version")
    potential = {}
    for title in getattr(run, "potcar_symbols", []) or []:
        parts = title.split()
        if len(parts) < 3:
            continue
        el = parts[1].split("_")[0]
        if el in potential and potential[el] != title:
            issues.append("potential_conflict")
        potential[el] = title
    if set(potential) != set(run.atomic_symbols):
        issues.append("potential_titles_missing")
    families = {v.split()[0] for v in potential.values()}
    method["potential_family"] = next(iter(families)) if len(families) == 1 else None
    if method.get("LDAU") or "RWIGS" in method:
        method["species_order"] = list(potential)
    if method.get("GGA"):
        method["GGA"] = str(method["GGA"]).strip().upper()
    fermi = getattr(run.tdos, "efermi", None)
    if fermi is None:
        issues.append("dos_fermi_missing")
    elif not math.isclose(fermi, run.efermi, abs_tol=1e-7, rel_tol=0):
        issues.append("fermi_reference_conflict")
    for key, value in method.items():
        if isinstance(value, str) and value.strip().lower() in ("unknown", "n/a", "?"):
            issues.append(f"unknown:{key}")
        if value is None or value == "" or value == []:
            issues.append(f"missing:{key}")
    if not params.get("LMETAGGA"):
        method["METAGGA"] = None
    return {
        "method": method,
        "parameter_sources": origins,
        "potential_titles": potential,
        "method_issues": issues,
        "dos_fermi_ev": fermi if fermi is not None and math.isfinite(fermi) else None,
    }


def compare_methods(samples, sources, errors, rows):
    issues = defaultdict(list)
    tasks = defaultdict(list)
    hashes = defaultdict(list)
    by_field = defaultdict(dict)
    atom_counts = {source["id"]: len(source["symbols"]) for source in sources}
    for item in samples:
        key = item["id"]
        task = item.get("task_id", "").strip()
        if task.lower() in ("", "unknown", "n/a", "none", "?"):
            issues[key].append("task_id_missing")
        else:
            tasks[task].append(key)
        hashes[item["source_sha256"].lower()].append(key)
    for groups, reason in ((tasks, "task_id_conflict"), (hashes, "duplicate_source")):
        for ids in groups.values():
            if len(ids) > 1:
                for key in ids:
                    issues[key].append(reason)
    for error in errors:
        issues[error["id"]].append("source_unverified")
    for source in sources:
        key = source["id"]
        if source["method_issues"]:
            issues[key].extend(source["method_issues"])
        for field, value in source["method"].items():
            if value is not None:
                by_field[field][key] = value
        for el, title in source["potential_titles"].items():
            by_field["potential." + el][key] = title
    # Different fixed spin populations are different DOS settings. Do not
    # require a gas-phase reference to share the slab's total spin.
    targets = {s["id"]: s.get("nupdown", {}) for s in sources}
    fixed = any(t.get("status") == "fixed" for t in targets.values())
    for key, target in targets.items():
        if target.get("status") in {"invalid", "conflict"}:
            issues[key].append("parameter_" + target["status"] + ":NUPDOWN")
        elif fixed:
            if "value" in target:
                by_field["NUPDOWN"][key] = target["value"]
            else:
                issues[key].append("missing:NUPDOWN")
    # An inactive default and an omitted tag need no new evidence. Once a
    # field or correction is active, compare its axis and center as well.
    profiles = {s["id"]: s.get("output_parameters", {}) for s in sources}
    if any(p.get("EFIELD") or p.get("LDIPOL") for p in profiles.values()):
        for name in ("EFIELD", "LDIPOL", "IDIPOL", "DIPOL"):
            by_field[name] = {key: profile.get(name) for key, profile in profiles.items()}
    for row in rows:
        if row["spin"] is None or row.get("projection_error"):
            issues[row["id"]].append("projection_unavailable")
        else:
            count = (
                len(row["atoms"])
                if row["orbital"] != "total"
                else atom_counts[row["id"]]
            )
            by_field["atom_count." + json.dumps([row["site"], row["orbital"]])][row["id"]] = count
    mismatches = {
        field: data
        for field, data in by_field.items()
        if len({json.dumps(v, sort_keys=True) for v in data.values()}) > 1
    }
    conflicts = any(
        "conflict" in reason or reason == "duplicate_source"
        for reasons in issues.values()
        for reason in reasons
    )
    status = (
        "incompatible"
        if conflicts or mismatches
        else "unknown"
        if issues
        else "single_sample"
        if len(samples) == 1
        else "compatible"
    )
    return {
        "policy": "vasp.xml.dos.strict.v1",
        "status": status,
        "issues": dict(issues),
        "mismatches": mismatches,
        "reference": "E-E_F per sample",
        "task_identity_verified": False,
        "potential_bytes_verified": False,
        "scope": "XML settings, automatic mesh, potential titles, atom counts and DOS Fermi alignment",
    }
