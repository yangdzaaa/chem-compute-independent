"""Join periodic electronic observations without modifying the DOS training contract."""

import csv
import hashlib
import io
import json
import math
from urllib.parse import quote

from chem_compute_vasp.electronic_descriptors import dos_batch, field_observation

FILES = {
    "bader": ["ACF.dat"],
    "ddec": ["DDEC6_even_tempered_net_atomic_charges.xyz"],
    "locpot": ["LOCPOT"],
    "moments": ["OUTCAR"],
    "cohp": ["COHPCAR.lobster", "ICOHPLIST.lobster", "lobsterout"],
}


def hashes(directory, names):
    result = {}
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 256_000_000:
            raise ValueError("file_missing_or_oversized")
        with path.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def match_positions(source, coords):
    from pymatgen.core import Lattice

    lattice = Lattice(source["lattice_angstrom"])
    actual = lattice.get_fractional_coords(coords)
    for a, b in zip(source["fractional"], actual, strict=True):
        dist = lattice.get_distance_and_image(a, b)[0]
        if not math.isfinite(dist) or dist > 1e-4:
            raise ValueError("ordered_positions_mismatch")


def slab(path, source, options):
    import numpy as np
    from pymatgen.io.vasp.outputs import Locpot

    grid = Locpot.from_file(str(path))
    if (
        list(grid.data) != ["total"]
        or [s.specie.symbol for s in grid.structure] != source["symbols"]
    ):
        raise ValueError("scalar_grid_or_species_mismatch")
    if not np.allclose(
        grid.structure.lattice.matrix, source["lattice_angstrom"], rtol=0, atol=1e-5
    ):
        raise ValueError("lattice_mismatch")
    match_positions(source, grid.structure.cart_coords)
    windows = options["windows"]
    a, b = windows["lower"]
    c, d = windows["upper"]
    if not 0 <= a < b <= c < d <= 1:
        raise ValueError("ordered_disjoint_windows_required")
    profile = grid.data["total"].mean(axis=(0, 1))
    x = np.arange(len(profile)) / len(profile)
    values = {}
    details = {}
    for side, (lo, hi) in windows.items():
        points = profile[(x >= lo) & (x < hi)]
        if len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("insufficient_vacuum_planes")
        span = float(np.ptp(points))
        vacuum = float(points.mean())
        details[side] = {
            "window": [lo, hi],
            "planes": len(points),
            "span_ev": span,
            "vacuum_ev": vacuum,
        }
        values["work_function." + side] = (
            vacuum - source["fermi_ev"] if span <= options["max_range_ev"] else None
        )
    return values, details


def site_properties(component, path, source, spec, sites):
    from servers.electronic_post import parse_bader_acf

    if component == "ddec":
        data = field_observation(path, {})["atoms"]
        if [r["symbol"] for r in data] != source["symbols"]:
            raise ValueError("species_mismatch")
        match_positions(source, [r["xyz_angstrom"] for r in data])
        arrays = {"ddec_net": [r["net_charge_e"] for r in data]}
    elif component == "bader":
        data = parse_bader_acf(path)
        if data["atom_count"] != len(source["symbols"]):
            raise ValueError("atom_count_mismatch")
        match_positions(
            source,
            [
                list(map(float, line.split()[1:4]))
                for line in path.read_text().splitlines()
                if line.split() and line.split()[0].isdigit()
            ],
        )
        arrays = {"bader_basin": data["basin_electrons"]}
        if "valence_e" in spec:
            arrays["bader_net"] = [
                v - q for v, q in zip(spec["valence_e"], data["basin_electrons"], strict=True)
            ]
    else:
        arrays = {"moment": moments(path, source)}
    return {
        f"{site}.{feature}": sum(array[i - 1] for i in ids)
        for site, ids in sites.items()
        for feature, array in arrays.items()
    }


def moments(path, source):
    import re

    from pymatgen.io.vasp.outputs import Outcar

    text = path.read_text(errors="replace")
    if source["method"]["ISPIN"] != 2 or re.search(r"magnetization \([yz]\)", text):
        raise ValueError("collinear_spin_required")
    run = Outcar(path)
    if run.efermi is None or abs(run.efermi - source["fermi_ev"]) > 1e-3:
        raise ValueError("fermi_mismatch")
    if "POSITION" not in text or "magnetization (x)" not in text:
        raise ValueError("final_frame_required")
    block = text.rsplit("POSITION", 1)[1].splitlines()
    coords = [list(map(float, line.split()[:3])) for line in block[2 : 2 + len(source["symbols"])]]
    match_positions(source, coords)
    values = [float(r["tot"]) for r in run.magnetization]
    if len(values) != len(coords):
        raise ValueError("incomplete_moment_table")
    return values


def bond(directory, source, spec, sites):
    import re

    import numpy as np
    from pymatgen.core import Lattice

    from servers.electronic_post import parse_lobster_cohp, parse_lobster_output

    quality = parse_lobster_output(directory / "lobsterout")
    if not quality["finished"] or not quality["spilling_by_occurrence_percent"]:
        raise ValueError("lobster_quality_missing")
    label = spec["bond_label"]
    result = parse_lobster_cohp(directory, label)
    if result["spin_polarized"] != (source["method"]["ISPIN"] == 2):
        raise ValueError("bond_spin_mismatch")
    record = result["list_record"]
    ids = result["sites_1based"]
    if (
        not record
        or record["translation"] is None
        or len(ids) != 2
        or not all(1 <= i <= len(source["symbols"]) for i in ids)
    ):
        raise ValueError("periodic_bond_required")
    if [re.sub(r"\d+$", "", s) for s in record["endpoints"]] != [
        source["symbols"][i - 1] for i in ids
    ]:
        raise ValueError("bond_species_mismatch")
    a, b = (np.array(source["fractional"][i - 1]) for i in ids)
    length = np.linalg.norm(
        Lattice(source["lattice_angstrom"]).get_cartesian_coords(b + record["translation"] - a)
    )
    if abs(length - result["length_angstrom"]) > 1e-3:
        raise ValueError("bond_image_mismatch")
    matched = [s for s, atoms in sites.items() if set(ids).intersection(atoms)]
    if not matched:
        raise ValueError("bond_outside_site")
    energies = result["energy_ev"]
    if not energies[0] <= 0 <= energies[-1] or not (np.diff(energies) > 0).all():
        raise ValueError("lobster_relative_grid_required")
    values = {}
    for channel, data in result["channels"].items():
        spin = channel if result["spin_polarized"] else "unpolarized"
        values["icohp." + spin] = data["list_value_raw"]
        values["cohp_at_ef." + spin] = float(np.interp(0, energies, data["raw"]))
    return values, {
        "label": label,
        "sites": matched,
        "indices": ids,
        "length_angstrom": float(length),
        "translation": record["translation"],
        "spilling_percent": quality["spilling_by_occurrence_percent"],
        "reference": "COHPCAR energy relative to LOBSTER Fermi",
        "sign": "raw",
    }


def material_dataset(root, batch, config):
    reused = []
    base = dos_batch(root, {**batch, "feature_matrix": True}, reuse=reused)
    matrix = base["feature_matrix"]
    export = matrix["ml_export"]
    sources = {s["id"]: s for s in base["sources"]}
    units = dict(export["feature_units"])
    components = config["components"]
    rows = []
    audit = {}
    for prov, raw in zip(matrix["provenance"], matrix["values"], strict=True):
        key = prov["id"]
        spec = config["files"].get(key, {})
        row = dict(zip(export["feature_columns"], raw, strict=True))
        rows.append(row)
        record = audit[key] = {
            "issues": {},
            "hashes": {},
            "directory": spec.get("directory"),
            "same_run_verified": False,
        }
        sites = {
            quote(r["site"], safe="").replace(".", "%2E"): r["atoms"]
            for r in prov["resolved_sites"]
            if r["atoms"]
        }
        for component in components:
            try:
                if key not in sources:
                    raise ValueError("source_unavailable")
                src = sources[key]
                directory = (root / spec["directory"]).resolve()
                if not directory.is_relative_to(root):
                    raise ValueError("outside_workdir")
                names = FILES[component]
                before = hashes(directory, names)
                record["hashes"].update(before)
                if any(spec.get("sha256", {}).get(n, v).lower() != v for n, v in before.items()):
                    raise ValueError("digest_mismatch")
                if component == "locpot":
                    values, record["platforms"] = slab(directory / names[0], src, config)
                elif component == "cohp":
                    values, record["bond"] = bond(directory, src, spec, sites)
                else:
                    if not sites:
                        raise ValueError("site_selection_required")
                    values = site_properties(component, directory / names[0], src, spec, sites)
                    if component == "bader":
                        record["declared_valence_e"] = spec.get("valence_e")
                if any(v is not None and not math.isfinite(v) for v in values.values()):
                    raise ValueError("nonfinite_value")
                if hashes(directory, names) != before:
                    raise ValueError("file_changed")
                if any(v is None for v in values.values()):
                    record["issues"][component] = "nonflat_vacuum_window"
                row.update(values)
                units.update(
                    {
                        k: "eV/eV"
                        if k.startswith("cohp_at_ef.")
                        else {"locpot": "eV", "cohp": "eV", "moments": "mu_B"}.get(component, "e")
                        for k in values
                    }
                )
            except Exception as exc:
                record["issues"][component] = (
                    str(exc)[:120] if isinstance(exc, ValueError) else type(exc).__name__
                )
    blockers = list(export["blockers"])
    for key, record in audit.items():
        if record["issues"]:
            blockers.append(f"{key}:component_failure")
        if (
            base.get("source_checks", {}).get(key, {}).get("structure", {}).get("status")
            != "matched"
        ):
            blockers.append(f"{key}:structure_unchecked")
    for row in rows:
        for feature in units:
            if row.setdefault(feature, None) is None:
                blockers.append("missing_features")
    content = None
    if not blockers:
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["sample_id", "task_id", "source_sha256", *units])
        for p, row in zip(matrix["provenance"], rows, strict=True):
            writer.writerow([p["id"], p["task_id"], p["source_sha256"], *(row[k] for k in units)])
        content = output.getvalue()
    status = "blocked" if not sources else "partial" if blockers else "ok"
    summary = {
        "samples": len(rows),
        "reused_dos": len(reused),
        "columns": len(units),
        "blockers": sorted(set(blockers)),
        "issues": {k: v["issues"] for k, v in audit.items() if v["issues"]},
        "training_ready": False,
        "csv_available": bool(content),
    }
    if not config.get("detail"):
        return {"status": status, "dataset_summary": summary}
    dataset = {
        "samples": matrix["samples"],
        "rows": rows,
        "sources": audit,
        "feature_units": units,
        "feature_columns": list(units),
        "csv": content,
        "sha256": hashlib.sha256(content.encode()).hexdigest() if content else None,
        "conventions": {
            "charge": "net positive for electron loss; basin is electron count",
            "moment": "signed collinear projection",
            "work_function": "scalar vacuum minus XML Fermi, fractional c windows",
            "icohp": "raw, negative bonding",
        },
    }
    json.dumps(dataset, allow_nan=False)
    return {**base, "status": status, "dataset_summary": summary, "dataset": dataset}
