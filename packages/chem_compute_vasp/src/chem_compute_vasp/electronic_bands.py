"""Read-only VASP band observations and follow-up input previews."""

import json
import math
from functools import lru_cache
from xml.etree import ElementTree as ET

from chem_compute_vasp.electronic_descriptors import checked_path


def unknown(reason):
    return {"type": "unknown", "gap_ev": None, "reason": reason}


def edges(table, kpoints, fermi):
    """Edges of a sampled XML band table. Occupations are fractions."""
    import numpy as np

    t = np.asarray(table, float)
    k = np.asarray(kpoints, float)
    if (
        fermi is None
        or not math.isfinite(fermi)
        or t.ndim != 3
        or t.shape[2] != 2
        or k.shape != (len(t), 3)
        or not np.isfinite(t).all()
        or not np.isfinite(k).all()
        or len(t) < 2
    ):
        return unknown("incomplete_sampling_or_reference")
    e = t[:, :, 0] - fermi
    occ = t[:, :, 1]
    if np.any((e.min(axis=0) < -1e-5) & (e.max(axis=0) > 1e-5)):
        return {"type": "metal", "gap_ev": 0.0, "reason": "sampled_band_crosses_fermi"}
    full = np.abs(occ - 1) < 1e-4
    empty = np.abs(occ) < 1e-4
    if not (full | empty).all() or not full.any(axis=1).all() or not empty.any(axis=1).all():
        return unknown("partial_occupations_or_edges_missing")
    val = np.where(full, e, -np.inf).max(axis=1)
    cond = np.where(empty, e, np.inf).min(axis=1)
    v = float(val.max())
    c = float(cond.min())
    if c <= v or v > 1e-5 or c < -1e-5:
        return unknown("ambiguous_reference_or_overlap")
    vi = np.flatnonzero(np.isclose(val, v, atol=1e-5, rtol=0))
    ci = np.flatnonzero(np.isclose(cond, c, atol=1e-5, rtol=0))
    points = {tuple(np.round(np.mod(k[i], 1), 7)) for i in vi}
    direct = any(tuple(np.round(np.mod(k[i], 1), 7)) in points for i in ci)
    return {
        "type": "direct" if direct else "indirect",
        "gap_ev": c - v,
        "minimum_direct_ev": float((cond - val).min()),
        "vbm_ev": v,
        "cbm_ev": c,
        "vbm_k_1based": (vi + 1).tolist(),
        "cbm_k_1based": (ci + 1).tolist(),
    }


def projection(path, atom, orbital, nions):
    """Keep only the requested ion and orbital while traversing projected bands."""
    stack = []
    selected = {}
    active = False
    for event, node in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            stack.append(node)
            if node.tag == "projected":
                active = True
                fields = []
                selected = {}
            continue
        if active and node.tag == "field" and stack[-3].tag == "projected":
            fields.append(node.text.strip())
        if active and node.tag == "set" and node.get("comment", "").startswith("band"):
            spin, kpoint, band = [
                int(x.get("comment").split()[-1].replace("spin", "")) for x in stack[-3:]
            ]
            rows = node.findall("r")
            if not 1 <= atom <= nions or len(rows) != nions or fields.count(orbital) != 1:
                raise ValueError("missing_projection_or_atom")
            values = rows[atom - 1].text.split()
            if len(values) != len(fields) or (spin, kpoint, band) in selected:
                raise ValueError("invalid_projection_table")
            selected[spin, kpoint, band] = float(values[fields.index(orbital)])
        if node.tag == "projected":
            active = False
        if len(stack) < 2 or not (
            active and node.tag == "r" and stack[-2].get("comment", "").startswith("band")
        ):
            node.clear()
        stack.pop()
    return selected


def preview(run, request):
    from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

    limits = []
    params = run.parameters
    if not run.converged_electronic or (params.get("NSW", 0) > 0 and not run.converged_ionic):
        limits.append("unconverged_parent")
    target = request["target"]
    if target != "scf" and (params.get("NSW", 0) > 0 or params.get("ICHARG", 0) >= 10):
        limits.append("require_static_scf_parent")
    if target == "bands" and (params.get("LHFCALC") or params.get("LMETAGGA")):
        limits.append("specialized_band_workflow_required")
    incar = Incar(dict(run.incar))
    for key in (
        "EDIFFG",
        "POTIM",
        "ISIF",
        "KSPACING",
        "KGAMMA",
        "IMAGES",
        "LCLIMB",
        "IOPT",
        "ISTART",
        "ICHARG",
    ):
        incar.pop(key, None)
    incar.update(
        NSW=0, IBRION=-1, ISTART=0, ICHARG=11 if target == "bands" else 2, LCHARG=target == "scf"
    )
    if target == "bands":
        kp = Kpoints.from_str(request["kpath"])
        if (
            kp.style.name != "Line_mode"
            or kp.num_kpts < 2
            or len(kp.kpts) % 2
            or len(kp.kpts) < 2
            or not str(kp.coord_type).lower().startswith("r")
        ):
            raise ValueError("reciprocal_line_mode_pairs_required")
        if any(a == b for a, b in zip(kp.kpts[::2], kp.kpts[1::2], strict=True)):
            raise ValueError("zero_length_segment")
        incar.update(ISMEAR=0, LORBIT=11)
    else:
        kp = Kpoints.gamma_automatic(request["mesh"])
        if target == "dos":
            incar.update(LORBIT=11, NEDOS=request["nedos"])
    return {
        "target": target,
        "blockers": limits,
        "requires_matching_chgcar": target == "bands",
        "required_artifacts": ["POSCAR", "INCAR", "KPOINTS"]
        + (["CHGCAR"] if target == "bands" else []),
        "parent_parameters": {
            k: params.get(k)
            for k in ("ISPIN", "LSORBIT", "LNONCOLLINEAR", "NELECT", "ENMAX", "LDAU", "LMAXMIX")
        },
        "write_policy": "preview_only_existing_directory_unchanged",
        "inputs": None
        if limits
        else {
            "POSCAR": Poscar(run.final_structure).get_str(),
            "KPOINTS": str(kp),
            "INCAR": str(incar),
        },
        "submitted": False,
        "mode": "preview",
        "policy": "static.gamma.v1",
    }


def read_band_run(path):
    """Avoid retaining every ion projection in the general Vasprun XML tree."""
    from io import BytesIO

    from pymatgen.io.vasp.outputs import Vasprun

    class BandRun(Vasprun):
        def _parse(self, stream, **kwargs):
            # Preserve the primary eigenvalue table, calculation metadata and DOS Fermi
            # level. Projection weights are selected separately from the original file.
            parser = ET.iterparse(stream, events=("start", "end"))
            skip = None
            for event, elem in parser:
                if event == "start" and elem.tag in ("projected", "partial") and skip is None:
                    skip = elem
                elif event == "end" and skip is not None:
                    elem.clear()
                    if elem is skip:
                        skip = None
            for parent in parser.root.iter():
                for child in list(parent):
                    if child.tag in ("projected", "partial"):
                        parent.remove(child)
            return super()._parse(BytesIO(ET.tostring(parser.root, encoding="utf-8")), **kwargs)

    return BandRun(path, parse_potcar_file=False, parse_projected_eigen=False, parse_dos=True)


def scf_reference(run, ref):
    from pathlib import Path

    import numpy as np

    parent = read_band_run(Path(ref["path"]))
    p = parent.parameters
    if (
        not parent.converged_electronic
        or p.get("NSW") != 0
        or p.get("ICHARG", 11) >= 10
        or parent.efermi is None
        or not math.isfinite(parent.efermi)
    ):
        raise ValueError("static_scf_reference_required")
    keys = [
        "ISPIN",
        "LSORBIT",
        "LNONCOLLINEAR",
        "ENMAX",
        "GGA",
        "NELECT",
        "LDAU",
        "LHFCALC",
        "LMETAGGA",
    ]
    if p.get("LDAU"):
        keys += ["LDAUTYPE", "LDAUU", "LDAUJ", "LDAUL"]
    if p.get("LHFCALC"):
        keys += ["AEXX", "HFSCREEN"]
    if p.get("LMETAGGA"):
        keys.append("METAGGA")
    if (
        not parent.potcar_symbols
        or parent.potcar_symbols != run.potcar_symbols
        or any(p.get(k) is None or p[k] != run.parameters.get(k) for k in keys)
    ):
        raise ValueError("scf_method_mismatch")
    a, b = parent.final_structure, run.final_structure
    if (
        a.species != b.species
        or not np.allclose(a.lattice.matrix, b.lattice.matrix, rtol=0, atol=1e-5)
        or any(
            a.lattice.get_distance_and_image(x, y)[0] > 1e-5
            for x, y in zip(a.frac_coords, b.frac_coords, strict=True)
        )
    ):
        raise ValueError("scf_geometry_mismatch")
    return float(parent.efermi)


def bands(path, item):
    import numpy as np

    run = read_band_run(path)
    params = run.parameters
    spinor = bool(params.get("LSORBIT") or params.get("LNONCOLLINEAR"))
    spin_count = 1 if spinor else params.get("ISPIN")
    ef = scf_reference(run, item["scf"]) if "scf" in item else run.efermi
    result = {
        "version": run.vasp_version,
        "spinor": spinor,
        "ispin": params.get("ISPIN"),
        "soc": params.get("LSORBIT"),
        "electronic_converged": bool(run.converged_electronic),
        "ionic_converged": bool(run.converged_ionic),
        "fermi_ev": ef,
        "scope": "sampled XML kpoints only",
        "reference": "E-E_F of matched SCF" if "scf" in item else "E-E_F",
        "channels": {},
    }
    if "next" in item:
        try:
            result["preview"] = preview(run, item["next"])
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            result["preview"] = {"inputs": None, "blockers": ["invalid_followup:" + str(exc)[:100]]}
    kp = np.asarray(run.actual_kpoints, float)
    if not run.eigenvalues or len(run.eigenvalues) != spin_count or ef is None:
        result["edges"] = unknown("missing_bands_spin_or_fermi")
        return result
    count = params["NBANDS"]
    if params.get("ICHARG", 0) >= 10 and "scf" not in item:
        result["reference_warning"] = "fixed_density_fermi_not_verified_against_scf"
    if item.get("kpath"):
        from pymatgen.io.vasp.inputs import Kpoints

        path_spec = Kpoints.from_str(item["kpath"])
        if (
            path_spec.style.name != "Line_mode"
            or not str(path_spec.coord_type).lower().startswith("r")
            or len(path_spec.kpts) % 2
            or path_spec.num_kpts < 2
        ):
            raise ValueError("reciprocal_line_mode_required")
        if path_spec.num_kpts * len(path_spec.kpts) // 2 != len(kp):
            raise ValueError("path_length_mismatch")
        expected = np.vstack(
            [
                np.linspace(a, b, path_spec.num_kpts)
                for a, b in zip(path_spec.kpts[::2], path_spec.kpts[1::2], strict=True)
            ]
        )
        if not np.allclose(kp - expected, np.rint(kp - expected), atol=1e-6, rtol=0):
            raise ValueError("path_coordinates_mismatch")
        result["path_verified"] = True
    if len(kp) * count * spin_count > 250000:
        raise ValueError("band_table_limit")
    result.update(
        kpoints_fractional=kp.tolist(), weights=list(run.actual_kpoints_weights), nbands=count
    )
    request = item.get("projection")
    weights = {}
    if request:
        try:
            weights = projection(path, request["atom"], request["orbital"], len(run.atomic_symbols))
            if len(weights) != count * len(kp) * spin_count * (4 if spinor else 1):
                raise ValueError("incomplete_projection")
            result["projection"] = {
                **request,
                "element": run.atomic_symbols[request["atom"] - 1],
                "component": "scalar",
            }
        except (ValueError, IndexError) as exc:
            weights = {}
            result["projection_error"] = str(exc)
    tables = []
    for spin, data in sorted(run.eigenvalues.items(), key=lambda pair: -int(pair[0])):
        if data.shape != (len(kp), count, 2) or not np.isfinite(data).all():
            raise ValueError("incomplete_band_table")
        tables.append(data)
        label = (
            ("spinor" if spinor else "unpolarized")
            if spin_count == 1
            else ("up" if int(spin) == 1 else "down")
        )
        channel = {
            "edges": edges(data, kp, ef)
            if run.converged_electronic
            else unknown("scf_not_converged")
        }
        if weights:
            channel["projection"] = [
                [weights[len(tables), i + 1, j + 1] for j in range(count)] for i in range(len(kp))
            ]
        channel.update(energy_ev=(data[:, :, 0] - ef).tolist(), occupation=data[:, :, 1].tolist())
        result["channels"][label] = channel
    result["edges"] = (
        edges(np.concatenate(tables, axis=1), kp, ef)
        if run.converged_electronic
        else unknown("scf_not_converged")
    )
    if "reference_warning" in result:
        for entry in [result, *result["channels"].values()]:
            entry["edges"] = unknown(result["reference_warning"])
    return result


@lru_cache(maxsize=8)
def parsed(path, digest, recipe):
    from chem_compute_vasp.electronic_spectra import gw, optics, wannier

    item = json.loads(recipe)
    reader = {"bands": bands, "optics": optics, "gw": gw, "wannier_eig": wannier}[
        item.get("kind", "bands")
    ]
    return json.dumps(reader(path, item), allow_nan=False, separators=(",", ":"))


def batch(root, options, *, cache=None):
    records = []
    errors = []
    hits = 0
    ids = set()
    for item in options["samples"]:
        key = item["id"]
        if key in ids:
            raise ValueError("duplicate_sample")
        ids.add(key)
        try:
            path = checked_path(root, item, 512_000_000)
            if "scf" in item:
                parent = checked_path(root, item["scf"], 512_000_000)
                item = {**item, "scf": {**item["scf"], "path": str(parent)}}
            before = parsed.cache_info().hits
            recipe = json.dumps(
                {k: v for k, v in item.items() if k not in ("id", "source_sha256", "path")},
                sort_keys=True,
            )

            def compute(path=path, item=item, recipe=recipe):
                raw = parsed(path, item["source_sha256"], recipe)
                checked_path(root, item, 512_000_000)
                if "scf" in item:
                    checked_path(root, item["scf"], 512_000_000)
                return raw

            raw = (
                cache.get(["analysis", item["source_sha256"], recipe], compute)
                if cache
                else compute()
            )
            checked_path(root, item, 512_000_000)
            if "scf" in item:
                checked_path(root, item["scf"], 512_000_000)
            hits += int(parsed.cache_info().hits > before)
            data = json.loads(raw)
            if not options.get("detail"):
                for channel in data.get("channels", {}).values():
                    for name in ("energy_ev", "occupation", "projection"):
                        channel.pop(name, None)
                data.pop("kpoints_fractional", None)
                data.pop("weights", None)
                for field in (
                    "quasiparticles",
                    "photon_ev",
                    "real",
                    "imag",
                    "epsilon_real",
                    "epsilon_imag",
                    "absorption_cm_inverse",
                    "eigenvalues_ev",
                ):
                    data.pop(field, None)
            records.append({**item, **data})
        except Exception as exc:
            errors.append(
                {"id": key, "reason": str(exc)[:160], "source_sha256": item["source_sha256"]}
            )
    return {
        "status": "blocked"
        if not records
        else "partial"
        if errors
        or any(
            r.get("projection_error")
            or r.get("preview", {}).get("blockers")
            or r.get("edges", {}).get("type") == "unknown"
            for r in records
        )
        else "ok",
        "records": records,
        "errors": errors,
        "reused": hits,
        "disk_hits": cache.hits if cache else 0,
        "scientifically_qualified": False,
    }
