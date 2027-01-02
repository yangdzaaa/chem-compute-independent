"""Preview three flat surface layers around one declared adatom. No site inference."""

import argparse
import csv
import json
from hashlib import file_digest, sha256
from io import StringIO
from pathlib import Path

import numpy as np
from ase.geometry import find_mic, get_layers
from ase.io.vasp import read_vasp, write_vasp
from chem_compute_ml.json_records import parse_json_record
from chem_compute_vasp.modeling.adapters import snapshot_to_ase
from chem_compute_vasp.modeling.common import LocalModelCandidate

COLUMNS = [f"L{i}_{field}" for i in (1, 2, 3) for field in ("nearest_A", "tied_atoms", "offset_A")]


def features(atoms, anchor):
    """One minimum image per explicit substrate atom, not an infinite coordination count."""
    if not all(atoms.pbc[:2]) or atoms.cell.rank != 3 or abs(atoms.get_volume()) < 1e-8:
        raise ValueError("requires a nonsingular slab periodic along a,b")
    slab = atoms[[i for i in range(len(atoms)) if i != anchor]]
    if len(set(slab.numbers)) != 1:
        raise ValueError("requires a unary substrate")
    # Orient +normal toward positive fractional c; use the actual skew cell.
    normal = np.cross(*atoms.cell[:2])
    normal /= np.linalg.norm(normal)
    if normal @ atoms.cell[2] < 0:
        normal *= -1
    vectors, distances = find_mic(slab.positions - atoms.positions[anchor], atoms.cell, atoms.pbc)
    heights = vectors @ normal
    if max(heights) >= 0 or min(heights) <= -0.5 * (normal @ atoms.cell[2]):
        raise ValueError("expected one top-side adatom and slab within half the normal cell height")
    # Place the adatom at fractional c=0.5 to avoid cutting a layer at a periodic seam.
    slab.positions[:] = vectors + 0.5 * atoms.cell[2]
    tags, levels = get_layers(slab, (0, 0, 1), tolerance=0.01)
    if len(levels) < 3 or min(np.diff(levels)) < 0.5:
        raise ValueError("requires at least three well-separated flat layers")
    offsets = np.linalg.norm(vectors - heights[:, None] * normal, axis=1)
    values = []
    for layer in range(len(levels)-1, len(levels)-4, -1):
        mask = tags == layer
        d = distances[mask]
        if np.ptp(heights[mask]) > 0.01:
            raise ValueError("layer is not flat")
        values.extend([round(float(d.min()), 6), int(sum(d <= d.min()+1e-5)), round(float(offsets[mask].min()), 6)])
    return dict(zip(COLUMNS, values, strict=True))


def records(raw):
    batch = parse_json_record(raw.decode("utf-8"))
    items = batch["candidates"]
    if (batch["status"] != "ok" or batch["operation"] != "adsorbate_coverage_enumeration"
            or not 1 <= len(items) <= 128 or batch["candidate_count"] != len(items)):
        raise ValueError("expected a successful coverage enumeration of 1-128 candidates")
    for key in ("input_sha256", "output_sha256"):
        if batch[key] != sha256(json.dumps([v[key] for v in items], separators=(",", ":")).encode()).hexdigest():
            raise ValueError("candidate list digest mismatch")
    rows = {}
    for item in items:
        c = LocalModelCandidate.model_validate(item)
        s = c.structure
        sites = c.metadata.get("site_ids", [])
        if (c.operation != batch["operation"] or c.output_sha256 != s.content_sha256
                or c.candidate_id in rows or not isinstance(sites, list) or len(sites) != 1):
            raise ValueError("ambiguous candidate, site declaration or structure binding")
        for text in (c.candidate_id, c.source_structure_ref, sites[0]):
            if not isinstance(text, str) or not text or not text.isprintable() or not text[0].isalnum():
                raise ValueError("invalid identifier")
        roles = [v.role for v in s.atom_identity]
        if roles.count("adsorbate") != 1 or roles.count("substrate") != len(roles)-1:
            raise ValueError("requires exactly one declared adsorbate atom and substrate atoms")
        index = roles.index("adsorbate")
        atoms = snapshot_to_ase(s)
        rows[c.candidate_id] = dict(
            sample_id=c.candidate_id, structure_sha256=s.content_sha256, parent=c.source_structure_ref,
            anchor_index_0=index, anchor=s.species[index], pbc="".join("T" if p else "F" for p in s.pbc),
            split="preview", declared_initial_site=sites[0], **features(atoms, index),
        )
    return list(rows.values())


def endpoint_rows(rows, raw, previews, receipt, expected_sha256, root):
    """Join a single pinned qualification, never infer matches by site or filename."""
    review = receipt.read_bytes()
    if sha256(review).hexdigest() != expected_sha256:
        raise ValueError("qualification digest mismatch")
    report = parse_json_record(review.decode("utf-8"))
    eq = report["endpoint_summary"]["geometry_equivalence"]
    n = len(rows)
    indices = list(range(1, n + 1))
    if (report["tool"] != "vasp_real_adsorption_qualify" or eq["status"] != "ok" or eq["skipped"]
            or [r["index"] for r in report["rows"]] != indices or len(previews) != n
            or not all(eq["groups"]) or sorted(i for g in eq["groups"] for i in g) != indices):
        raise ValueError("incomplete or reordered endpoint batch")
    groups = {i: g for g in eq["groups"] for i in g}
    # Replay the unchanged-order ASE conversion used by vasp_recommend_task_settings.
    sources = {}
    for item, row in zip(parse_json_record(raw.decode("utf-8"))["candidates"], rows, strict=True):
        atoms = snapshot_to_ase(LocalModelCandidate.model_validate(item).structure)
        buf = StringIO()
        write_vasp(buf, atoms, direct=True, sort=False)
        sources[sha256(buf.getvalue().encode()).hexdigest()] = (atoms, row)
    if len(sources) != n:
        raise ValueError("ambiguous initial geometry")
    planned = {}
    for path in previews:
        content = path.read_bytes()
        plan = parse_json_record(content.decode("utf-8"))
        identity = plan["structure_identity"]
        source = identity["source_sha256"]
        text = plan["files"]["POSCAR"]["content"]
        digest = sha256(text.encode()).hexdigest()
        if (plan["status"] != "preview" or plan["task_family"] != "adsorption"
                or digest != identity["planned_sha256"] or source not in sources or digest in planned):
            raise ValueError("missing, duplicated or mismatched POSCAR preview")
        atoms, row = sources.pop(source)
        poscar = read_vasp(StringIO(text))
        if (not np.array_equal(atoms.numbers, poscar.numbers) or not np.allclose(atoms.cell, poscar.cell, rtol=0, atol=1e-8)
                or not np.allclose(atoms.positions, poscar.positions, rtol=0, atol=1e-8)):
            raise ValueError("POSCAR atom order or coordinates changed")
        row.update(source_poscar_sha256=source, preview_sha256=sha256(content).hexdigest())
        planned[digest] = (row, len(atoms))
    for r in report["rows"]:
        initial = r["poscar_sha256"]
        if initial not in planned:
            raise ValueError("missing or duplicate endpoint source")
        row, count = planned.pop(initial)
        group = groups[r["index"]]
        site = r["final_site"]
        check = site["endpoint_identity"]
        frame = r["endpoint_frame"]
        alignment = frame["energy_alignment"]
        if (r["qualification_status"] != "pass" or r["blockers"] or r["geometry_evidence"] != "ionic_converged"
                or frame["status"] != "matched" or frame["blockers"] or alignment["status"] != "consistent_index"
                or alignment["blockers"] or site["geometry_group_indices"] != group
                or check["reference_sha256"] != initial or check["source_poscar_sha256"] != r["contcar_sha256"]
                or not isinstance(check["retain_original_label"], bool)
                or r["substrate_indices_1based"] != [i+1 for i in range(count) if i != row["anchor_index_0"]]):
            raise ValueError("unverified endpoint frame, atom roles or group")
        folder = Path(r["output_directory"])
        if not folder.is_absolute() or folder.is_symlink() or folder.resolve(strict=True).parent != root:
            raise ValueError("expected direct child of declared output root")
        outputs = r["output_sha256"]
        for name, digest in (("POSCAR", initial), ("CONTCAR", r["contcar_sha256"]),
                             ("OUTCAR", outputs["OUTCAR"]), ("vasprun.xml", outputs["vasprun.xml"])):
            file = folder / name
            if file.is_symlink() or not file.is_file():
                raise ValueError("expected regular output file")
            with file.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"stale {name} at row {r['index']}")
        row.update(initial_poscar_sha256=initial, final_contcar_sha256=r["contcar_sha256"],
                   review_sha256=expected_sha256, review_row_1based=r["index"],
                   retain_initial_label=check["retain_original_label"],
                   endpoint_group=expected_sha256 + ":" + ",".join(map(str, group)))


def attach_splits(rows, path):
    """Import partitions only, not old features, labels or equivalence groups."""
    raw = path.read_bytes()
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    names = reader.fieldnames or []
    if (not {"sample_id", "structure_sha256", "split"}.issubset(names)
            or len(names) != len(set(names)) or not all(names)):
        raise ValueError("expected unique CSV columns including sample_id, structure_sha256, split")
    pending = {r["sample_id"]: r for r in rows}
    for number, old in enumerate(reader, 1):
        row = pending.pop(old["sample_id"], None)
        if row is None or None in old or None in old.values():
            raise ValueError(f"unknown, duplicate or malformed CSV record {number}")
        for field in ("structure_sha256", "parent", "review_sha256", "review_row_1based",
                      "initial_poscar", "initial_poscar_sha256", "final_contcar", "final_contcar_sha256"):
            if field in old and old[field] != str(row[field if field in row else field + "_sha256"]):
                raise ValueError(f"CSV record {number}: mismatched {field}")
        split = old["split"]
        if not split or not split[0].isalnum() or not split.isprintable() or split != split.strip():
            raise ValueError(f"invalid split at CSV record {number}")
        row.update(split=split, split_source_record_1based=number)
    if pending:
        raise ValueError("existing CSV does not cover the candidate batch")
    return sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("new_csv", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--previews", nargs="+", type=Path)
    parser.add_argument("--existing-splits", type=Path, help="audit an existing CSV against qualified endpoints")
    args = parser.parse_args()
    raw = args.result.read_bytes()
    rows = records(raw)
    groups = ["parent"]
    endpoint = (args.qualification, args.sha256, args.output_root, args.previews)
    if any(value is not None for value in endpoint):
        if not all(endpoint):
            parser.error("provide --qualification, --sha256, --output-root and --previews together")
        try:
            endpoint_rows(rows, raw, args.previews, args.qualification, args.sha256, args.output_root.resolve(strict=True))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            parser.error(f"endpoint review rejected: {exc}")
        groups.append("endpoint_group")
    if args.existing_splits:
        if not args.qualification:
            parser.error("--existing-splits requires endpoint review")
        try:
            split_digest = attach_splits(rows, args.existing_splits)
        except (ValueError, OSError, csv.Error) as exc:
            parser.error(f"existing splits rejected: {exc}")
        # freeze_dataset reports the first leakage. Check the endpoint before its parent.
        groups = ["endpoint_group", "parent"]
    with args.new_csv.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    refs = ["sha256:" + sha256(raw).hexdigest()]
    if args.qualification:
        refs.append("sha256:" + args.sha256)
    if args.existing_splits:
        refs.append("sha256:" + split_digest)
    request = dict(
        dataset_id="surface.geometry.preview", source_path=str(args.new_csv.resolve()), source_refs=refs,
        split_strategy=dict(strategy_id="group", strategy="fixed_column", split_column="split",
                            method_profile_ref="parent-preview", source_refs=refs, group_columns=groups),
        feature_recipe=dict(recipe_id="layer-mic-v1", feature_columns=COLUMNS, target_column="declared_initial_site",
                            method_profile_ref="ase.get_layers(001)+find_mic", source_refs=refs),
    )
    print(json.dumps(request, indent=2))


if __name__ == "__main__":
    main()
