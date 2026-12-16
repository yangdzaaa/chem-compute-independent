"""Pair clean and adsorbed sites using a declared, geometry-checked bijection."""

import csv
import hashlib
import io
import json
import math
from urllib.parse import quote


def mapping(ads, clean, atoms, pair):
    import numpy as np
    from pymatgen.core import Lattice

    ids = pair["clean_to_adsorbed"]
    if len(ids) != len(clean["symbols"]) or sorted(ids) != sorted(
        set(range(1, len(ads["symbols"]) + 1)) - set(atoms)
    ):
        raise ValueError("substrate_mapping_not_bijective")
    if not np.allclose(ads["lattice_angstrom"], clean["lattice_angstrom"], atol=1e-5, rtol=0):
        raise ValueError("clean_lattice_mismatch")
    lattice = Lattice(clean["lattice_angstrom"])
    shifts = []
    images = []
    for i, j in enumerate(ids):
        if clean["symbols"][i] != ads["symbols"][j - 1]:
            raise ValueError("mapped_species_mismatch")
        dist, image = lattice.get_distance_and_image(
            clean["fractional"][i], ads["fractional"][j - 1]
        )
        if not np.isfinite(dist) or dist > pair["max_shift_angstrom"]:
            raise ValueError("mapped_displacement_exceeded")
        shifts.append(float(dist))
        images.append(image.tolist())
    return shifts, images


def one(root, batch, config, cache, ads, row, audit, units, components, render, ads_survey):
    key = ads["id"]
    spec = config["files"][key]
    pair = spec["pair"]
    energy = spec["energy"]
    meta = spec["adsorption"]
    if "adsorption" in audit["issues"] or "mapping" in audit["issues"]:
        raise ValueError("adsorbed_site_conflict")
    if "static_evidence" in audit["issues"]:
        raise ValueError("adsorbed_static_evidence_unverified")
    ids = pair["clean_to_adsorbed"]
    site = pair["site"]
    if sorted(ids) != sorted(set(range(1, len(ads["symbols"]) + 1)) - set(meta["atoms"])):
        raise ValueError("substrate_mapping_not_bijective")
    mapped = [s for s in audit["resolved_sites"] if s["site"] == site and s["atoms"]]
    if not mapped or any(j not in ids for j in mapped[0]["atoms"]):
        raise ValueError("missing_or_unmapped_projection")
    if any(s["atoms"] != mapped[0]["atoms"] for s in mapped):
        raise ValueError("inconsistent_orbital_site_mapping")
    before = [ids.index(j) + 1 for j in mapped[0]["atoms"]]
    selections = [dict(site=site, atoms=before, orbital=s["orbital"]) for s in mapped]
    sample = energy["clean"]
    cid = sample["id"]
    if sample["source_sha256"].lower() == ads["source_sha256"].lower():
        raise ValueError("duplicate_pair_source")
    options = {k: v for k, v in config.items() if k not in ("study", "files", "paired_training")}
    clean_spec = dict(pair)
    if "band_projection" in spec and spec["band_projection"]["atom"] in ids:
        projection = spec["band_projection"]
        clean_spec["band_projection"] = dict(projection, atom=ids.index(projection["atom"]) + 1)
    options.update(detail=True, files={cid: clean_spec})
    attachment = {"structure": pair["structure"]} if "structure" in pair else {}
    result = render(
        root,
        dict(
            batch,
            samples=[dict(sample, task_id=pair.get("clean_task_id", cid), evidence=attachment)],
            selections=selections,
        ),
        options,
        cache=cache,
        clean_run=True,
    )
    if not result["sources"]:
        raise ValueError(result["errors"][0]["reason"])
    clean = result["sources"][0]
    shifts, images = mapping(ads, clean, meta["atoms"], pair)
    if any(
        s["method_issues"] or not s["electronic_converged"] or not s["ionic_converged"]
        for s in (ads, clean)
    ):
        raise ValueError("method_or_convergence_unconfirmed")
    if (
        ads["method"] != clean["method"]
        or ads["corrections"] != clean["corrections"]
        or any(ads["potential_titles"].get(el) != t for el, t in clean["potential_titles"].items())
    ):
        raise ValueError("pair_method_mismatch")
    data = result["dataset"]
    old = data["sources"][cid]
    if "static_evidence" in old["issues"]:
        raise ValueError("clean_static_evidence_unverified")
    if "structure" in pair and data["source_checks"][cid]["structure"]["status"] != "matched":
        raise ValueError("clean_structure_evidence_mismatch")
    clean_static, ads_static = old.get("static_evidence"), audit.get("static_evidence")
    if bool(clean_static) != bool(ads_static):
        raise ValueError("incomplete_pair_static_evidence")
    axis_check = spin_alignment(
        old.get("moments_mu_b"),
        audit.get("moments_mu_b"),
        ids,
        config.get("moment_threshold_mu_b", 0.001),
    )
    checks = {}
    for label, src, entry in (("clean", clean, old), ("adsorbed", ads, audit)):
        checks[label] = dict(
            bader=entry["bader_total_e"] - src["electrons"]
            if "bader_total_e" in entry and src["electrons"] is not None
            else None,
            ddec=entry.get("ddec_residual_e", entry.get("ddec_sum_e")),
        )
    changes = {}
    prefix = quote(site, safe="").replace(".", "%2E") + "."
    for name, unit in units.items():
        kind = components[name]
        if not name.startswith((prefix, "dos." + prefix)) and kind not in (
            "cohp",
            "coop",
            "locpot",
            "bands",
        ):
            continue
        value = row.get(name)
        original = data["rows"][0].get(name)
        reason = audit["issues"].get(kind) or old["issues"].get(kind)
        if data["feature_units"].get(name) != unit:
            reason = reason or "unit_mismatch"
        elif value is None or original is None:
            reason = reason or (
                "missing_orbital_or_spin_projection"
                if kind in {"dos", "occupied"} and name.startswith(("dos." + prefix, prefix))
                else "unavailable_side"
            )
        elif kind in ("bader", "ddec"):
            if clean_static and clean_static["charge_reference"] != ads_static["charge_reference"]:
                reason = "pair_charge_reference_mismatch"
            if any(
                v[kind] is None or abs(v[kind]) > pair["charge_tolerance_e"]
                for v in checks.values()
            ):
                reason = "charge_balance_unconfirmed"
            if (
                kind == "bader"
                and name.endswith("_net")
                and any(
                    pair["valence_e"][i - 1] != spec["valence_e"][ids[i - 1] - 1] for i in before
                )
            ):
                reason = "valence_mismatch"
        elif kind == "locpot" and "surface" not in config:
            reason = "surface_orientation_unchecked"
        elif (
            kind == "locpot"
            and clean_static
            and clean_static["local_potential"] != ads_static["local_potential"]
        ):
            reason = "pair_potential_definition_mismatch"
        elif kind in ("cohp", "coop"):
            prev = old[kind]
            current = audit[kind]
            a, b = prev["indices"]
            image = [
                t + ib - ia
                for t, ia, ib in zip(prev["translation"], images[a - 1], images[b - 1], strict=True)
            ]
            endpoints = [ids[a - 1], ids[b - 1]]
            actual = [current["indices"], current["translation"]]
            if actual not in ([endpoints, image], [endpoints[::-1], [-value for value in image]]):
                reason = "bond_identity_mismatch"
        changes[name] = dict(
            clean=original,
            adsorbed=value,
            unit=unit,
            delta=None if reason else value - original,
            reason=reason,
        )
    for name, change in window_changes(
        site,
        config.get("dos_windows", ()),
        ads_survey,
        result.get("survey", {}).get("records", {}).get(cid, {}),
    ).items():
        changes[name] = change
    if axis_check == "mapped_sign_reversal":
        for name, change in changes.items():
            spin_resolved = ".up." in name or ".down." in name or name.endswith((".up", ".down"))
            if spin_resolved and not change["reason"]:
                change.update(delta=None, reason="spin_channel_sign_alignment_unverified")
    clean_structure = data["source_checks"].get(cid, {}).get("structure", {})
    return dict(
        material_id=energy["material_id"],
        parent_id=meta["parent_id"],
        facet=pair["facet"],
        site=site,
        adsorbate=meta["species"],
        clean_atoms=before,
        adsorbed_atoms=mapped[0]["atoms"],
        clean_to_adsorbed=ids,
        shifts_angstrom=shifts,
        images=images,
        charge_residual_e=checks,
        changes=changes,
        clean_sha256=clean["source_sha256"],
        adsorbed_sha256=ads["source_sha256"],
        clean_task_id=clean.get("task_id"),
        adsorbed_task_id=ads.get("task_id"),
        clean_structure_status=clean_structure.get("status"),
        clean_structure_sha256=clean_structure.get("sha256"),
        static_evidence=[clean_static, ads_static],
        clean_hashes=old["hashes"],
        adsorbed_hashes=audit["hashes"],
        sampled_edges=[r.get("sampled_edges") for r in (old, audit)],
        fermi_ev=[clean["fermi_ev"], ads["fermi_ev"]],
        spin_alignment=axis_check,
    )


def spin_alignment(clean, adsorbed, mapping, threshold):
    if clean is None or adsorbed is None:
        return "unobserved"
    products = [
        a * adsorbed[j - 1]
        for a, j in zip(clean, mapping, strict=True)
        if abs(a) > threshold and abs(adsorbed[j - 1]) > threshold
    ]
    if products and max(products) < 0:
        return "mapped_sign_reversal"
    return "mapped_signs_observed" if products else "no_resolved_mapped_moments"


def window_changes(site, windows, adsorbed, clean):
    def index(record):
        return {
            (value["reference"], tuple(value["window_ev"]), value["orbital"], value["spin"]): value
            for value in record.get("moments", ())
            if value["site"] == site and value["spin"]
        }

    a, b = index(clean), index(adsorbed)
    changes = {}
    prefix = quote(site, safe="").replace(".", "%2E")
    for i, request in enumerate(windows, 1):
        selected = request["reference"], tuple(request["window_ev"])
        for key in sorted(a.keys() | b.keys()):
            if key[:2] != selected:
                continue
            clean_value, ads_value = a.get(key, {}), b.get(key, {})
            reason = (
                clean_value.get("reason")
                or ads_value.get("reason")
                or (None if clean_value and ads_value else "missing_orbital_or_spin_projection")
            )
            for metric, unit in (("states", "states"), ("center_ev", "eV"), ("width_ev", "eV")):
                old, new = clean_value.get(metric), ads_value.get(metric)
                missing = reason or (
                    None if old is not None and new is not None else "unavailable_side"
                )
                changes[f"pdos_window.{i}.{prefix}.{key[2]}.{key[3]}.{metric}"] = {
                    "clean": old,
                    "adsorbed": new,
                    "delta": None if missing else new - old,
                    "unit": unit,
                    "reason": missing,
                    **request,
                    "zero_ev": [clean_value.get("zero_ev"), ads_value.get("zero_ev")],
                }
    return changes


def compare(root, batch, config, cache, sources, rows, audit, units, components, render, survey):
    records = {}
    errors = {}
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    fields = [
        "material_id",
        "parent_id",
        "facet",
        "site",
        "adsorbate",
        "clean_atoms",
        "adsorbed_atoms",
        "clean_sha256",
        "adsorbed_sha256",
        "clean_task_id",
        "adsorbed_task_id",
    ]
    writer.writerow(
        [
            "sample_id",
            *fields,
            "feature",
            "clean",
            "adsorbed",
            "delta",
            "unit",
            "reason",
            "reference",
            "window_ev",
            "zero_ev",
            "clean_hashes",
            "adsorbed_hashes",
        ]
    )
    for item, row in zip(batch["samples"], rows, strict=True):
        key = item["id"]
        if "pair" not in config["files"].get(key, {}):
            continue
        try:
            record = one(
                root,
                batch,
                config,
                cache,
                sources[key],
                row,
                audit[key],
                units,
                components,
                render,
                (survey or {}).get("records", {}).get(key, {}),
            )
            records[key] = record
            for name, change in record["changes"].items():
                writer.writerow(
                    [
                        key,
                        *(record[k] for k in fields),
                        name,
                        *(change[k] for k in ("clean", "adsorbed", "delta", "unit", "reason")),
                        change.get("reference"),
                        json.dumps(change.get("window_ev")),
                        json.dumps(change.get("zero_ev")),
                        json.dumps(record["clean_hashes"], sort_keys=True),
                        json.dumps(record["adsorbed_hashes"], sort_keys=True),
                    ]
                )
        except Exception as exc:
            errors[key] = str(exc)[:160]
            writer.writerow([key, *([None] * (len(fields) + 5)), errors[key], *([None] * 5)])
    content = out.getvalue()
    incomplete = len(errors) + sum(
        any(c["reason"] for c in r["changes"].values()) for r in records.values()
    )
    return dict(
        records=records,
        errors=errors,
        summary=dict(paired=len(records), incomplete=incomplete, errors=errors),
        csv=content,
        sha256=hashlib.sha256(content.encode()).hexdigest(),
        reference="adsorbed minus clean; DOS windows use the declared origin in each state",
        identity_verified=False,
    )


def pair_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def training_handoff(paired, analysis, options, config, batch):
    """Create the existing grouped regression request from verified pair deltas."""
    requested = options["features"]
    labels = analysis["ml_handoff"]
    records = paired["records"]
    blockers = list(labels["blockers"])
    if len(labels["labels"]) < 2:
        blockers.append("paired_labels_unavailable")
    rows = []
    conventions = {}
    contexts = set()
    for label in labels["labels"]:
        key = label["sample_id"]
        pair = records.get(key)
        if not pair or pair["adsorbed_sha256"] != label["source_sha256"]:
            blockers.append(f"{key}:pair_source_unavailable")
            continue
        if pair["clean_structure_status"] != "matched":
            blockers.append(f"{key}:clean_structure_evidence_required")
        contexts.add((pair["facet"], tuple(pair["adsorbate"]), pair["site"]))
        evidence = pair["static_evidence"][0] or {}
        values = []
        definitions = {}
        for name in requested:
            change = pair["changes"].get(name, {})
            delta = change.get("delta")
            if delta is None or not math.isfinite(delta):
                blockers.append(
                    f"{key}:{name}:{change.get('reason') or 'paired_feature_unavailable'}"
                )
                continue
            values.append(delta)
            definitions[name] = {
                k: change[k] for k in ("unit", "reference", "window_ev") if k in change
            }
            if name.endswith((".bader_net", ".bader_basin", ".ddec_net")):
                definitions[name]["charge_reference"] = evidence.get("charge_reference")
            if name.startswith("work_function.") or name.endswith(".potential_minus_ef"):
                definitions[name]["local_potential"] = evidence.get("local_potential")
        if len(values) != len(requested):
            continue
        if conventions and conventions != definitions:
            blockers.append(f"{key}:paired_feature_convention_mismatch")
        conventions = definitions
        rows.append(
            {
                **label,
                "values": values,
                "source_sha256": pair_digest(
                    {
                        "clean": pair["clean_sha256"],
                        "adsorbed": pair["adsorbed_sha256"],
                        "clean_companions": pair["clean_hashes"],
                        "adsorbed_companions": pair["adsorbed_hashes"],
                        "values": dict(zip(requested, values, strict=True)),
                        "clean_structure": pair["clean_structure_sha256"],
                        "clean_to_adsorbed": pair["clean_to_adsorbed"],
                        "sites": [pair["clean_atoms"], pair["adsorbed_atoms"]],
                        "fermi_ev": pair["fermi_ev"],
                        "spin_alignment": pair["spin_alignment"],
                    }
                ),
            }
        )
    if len(contexts) > 1:
        blockers.append("mixed_pair_facet_adsorbate_or_site")
    if (
        len({tuple(row["values"]) for row in rows}) < 2
        or len({row["material_id"] for row in rows}) < options["folds"]
    ):
        blockers.append("insufficient_paired_training_variation_or_groups")
    recipe = {
        "features": conventions,
        "request_order": requested,
        "change": "adsorbed_minus_clean",
        "surface": config.get("surface"),
        "bond_window_ev": config.get("bond_window_ev"),
        "grid_policy": config.get("grid_policy", "exact"),
        "dos_window_ev": batch["window_ev"],
        "near_fermi_ev": batch["near_fermi_ev"],
        "matrix_spin": batch.get("matrix_spin"),
        "moment_threshold_mu_b": config.get("moment_threshold_mu_b", 0.001),
    }
    target = labels["target"]
    return {
        "status": "blocked" if blockers else "ready",
        "blockers": sorted(set(blockers)),
        "paired_csv_sha256": paired["sha256"],
        "recipe": recipe,
        "regression": None
        if blockers
        else {
            "operation": "grouped_regression_v1",
            "features": [
                {
                    "name": name,
                    "unit": conventions[name]["unit"],
                    "source": "paired_electronic:" + pair_digest(recipe),
                }
                for name in requested
            ],
            "target": target,
            "rows": rows,
            "seed": options["seed"],
            "folds": options["folds"],
            "export_model": True,
        },
    }
