"""Pair clean and adsorbed sites using a declared, geometry-checked bijection."""

import csv
import hashlib
import io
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


def one(root, batch, config, cache, ads, row, audit, units, components, render):
    key = ads["id"]
    spec = config["files"][key]
    pair = spec["pair"]
    energy = spec["energy"]
    meta = spec["adsorption"]
    if "adsorption" in audit["issues"] or "mapping" in audit["issues"]:
        raise ValueError("adsorbed_site_conflict")
    ids = pair["clean_to_adsorbed"]
    site = pair["site"]
    if sorted(ids) != sorted(set(range(1, len(ads["symbols"]) + 1)) - set(meta["atoms"])):
        raise ValueError("substrate_mapping_not_bijective")
    mapped = [s for s in audit["resolved_sites"] if s["site"] == site and s["atoms"]]
    if not mapped or any(j not in ids for j in mapped[0]["atoms"]):
        raise ValueError("missing_or_unmapped_projection")
    before = [ids.index(j) + 1 for j in mapped[0]["atoms"]]
    selections = [dict(site=site, atoms=before, orbital=s["orbital"]) for s in mapped]
    sample = energy["clean"]
    cid = sample["id"]
    if sample["source_sha256"].lower() == ads["source_sha256"].lower():
        raise ValueError("duplicate_pair_source")
    options = {k: v for k, v in config.items() if k not in ("study", "files")}
    options.update(detail=True, files={cid: pair})
    result = render(
        root,
        dict(batch, samples=[dict(sample, task_id=cid)], selections=selections),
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
    checks = {}
    for label, src, entry in (("clean", clean, old), ("adsorbed", ads, audit)):
        checks[label] = dict(
            bader=entry["bader_total_e"] - src["electrons"]
            if "bader_total_e" in entry and src["electrons"] is not None
            else None,
            ddec=entry.get("ddec_sum_e"),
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
        if data["feature_units"].get(name) != unit or value is None or original is None:
            reason = reason or "unavailable_or_unit_mismatch"
        elif kind in ("bader", "ddec"):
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
        elif kind in ("cohp", "coop"):
            prev = old[kind]
            current = audit[kind]
            a, b = prev["indices"]
            image = [
                t + ib - ia
                for t, ia, ib in zip(prev["translation"], images[a - 1], images[b - 1], strict=True)
            ]
            if [ids[a - 1], ids[b - 1]] != current["indices"] or image != current["translation"]:
                reason = "bond_identity_mismatch"
        changes[name] = dict(
            clean=original,
            adsorbed=value,
            unit=unit,
            delta=None if reason else value - original,
            reason=reason,
        )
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
        clean_hashes=old["hashes"],
        adsorbed_hashes=audit["hashes"],
        sampled_edges=[r.get("sampled_edges") for r in (old, audit)],
        fermi_ev=[clean["fermi_ev"], ads["fermi_ev"]],
    )


def compare(root, batch, config, cache, sources, rows, audit, units, components, render):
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
    ]
    writer.writerow(
        ["sample_id", *fields, "feature", "clean", "adsorbed", "delta", "unit", "reason"]
    )
    for item, row in zip(batch["samples"], rows, strict=True):
        key = item["id"]
        if "pair" not in config["files"].get(key, {}):
            continue
        try:
            record = one(
                root, batch, config, cache, sources[key], row, audit[key], units, components, render
            )
            records[key] = record
            for name, change in record["changes"].items():
                writer.writerow(
                    [
                        key,
                        *(record[k] for k in fields),
                        name,
                        *(change[k] for k in ("clean", "adsorbed", "delta", "unit", "reason")),
                    ]
                )
        except Exception as exc:
            errors[key] = str(exc)[:160]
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
        reference="adsorbed minus clean, DOS relative to each Fermi level, neutral DDEC cells",
        identity_verified=False,
    )
